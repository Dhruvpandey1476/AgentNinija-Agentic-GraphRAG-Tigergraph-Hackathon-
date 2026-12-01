"""The agent's tools. Each one runs one or more installed TigerGraph queries
(r2/tg.py logs every call) and formats the rows compactly for the LLM.

Python here only resolves loosely worded names to graph keys (token overlap,
no question-specific rules) and does arithmetic the LLM should not do in its
head (max / min over a trend, gross / budget ratios).
"""
import json
import os
import re

from r2 import settings
from r2.text import compact_key, event_tokens, name_key, search_tokens

_GENDERS = {"men", "women", "mixed"}


def _manifest():
    p = os.path.join(settings.ROOT, "outputs", "build_manifest.json")
    try:
        with open(p, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


MANIFEST = _manifest()
SPORTS = MANIFEST.get("sports", {})          # sport_key -> display name


def resolve_sport(s):
    """Free-text sport -> sport_key ('' if none given)."""
    if not s:
        return ""
    k = name_key(s)
    if not SPORTS or k in SPORTS:
        return k
    toks = set(k.split())
    # 'alpine skier' -> 'alpine skiing'; 'long track speed skating' -> 'speed skating'
    best, best_score = k, 0.0
    for sk in SPORTS:
        st = set(sk.split())
        stems = {t[:5] for t in st}
        hit = len({t[:5] for t in toks} & stems)
        if hit == 0:
            continue
        score = hit / len(st) - 0.01 * len(st - toks)
        if score > best_score:
            best, best_score = sk, score
    return best


def _vocab(sport_key):
    v = MANIFEST.get("event_vocab", {})
    if sport_key and sport_key in v:
        return set(v[sport_key])
    out = set()
    for toks in v.values():
        out.update(toks)
    return out


def match_names(query, names, sport_key=""):
    """Rank candidate event names against a loosely worded event description.

    Hard constraints: gender words and numbers in the query must all appear
    in the candidate ('men' never matches 'women'; '4 x 100' never matches
    '100'). Other query words count only if they occur in some event name of
    the sport in ANY year (so 'exercise' in 'floor exercise' or the sport's
    own name is ignored, but 'relay' is not). Returns (names, quality) with
    quality 'exact' (every counted word present, nothing extra) or 'partial'.
    """
    qt = [t for t in event_tokens(query) if t not in ("event", "events", "final", "olympic", "s", "the")]
    vocab = _vocab(sport_key) | {t for n in names for t in event_tokens(n)}
    hard = {t for t in qt if t in _GENDERS or re.match(r"^[+]?\d", t) or t == "x"}
    soft = [t for t in qt if t not in hard and t in vocab]
    scored = []
    for n in names:
        cs = set(event_tokens(n))
        if not hard <= cs:
            continue
        if not (hard & _GENDERS) and (cs & _GENDERS) and (set(qt) & _GENDERS):
            continue
        matched = len(set(soft) & cs)
        if soft and matched * 2 < len(set(soft)):
            continue                    # covers less than half the description
        extras = len(cs - hard - set(soft))
        scored.append((matched, -extras, n))
    if not scored:
        return [], "none"
    scored.sort(reverse=True)
    top = scored[0][:2]
    best = [n for m, e, n in scored if (m, e) == top]
    quality = "exact" if top[0] == len(set(soft)) and top[1] == 0 else "partial"
    return best, quality


def _bare(k):
    k = k.split(".", 1)[1] if "." in k and not k.startswith("@") else k
    return k.lstrip("@")


def _rows(result, key):
    """Rows of one PRINTed set, flattened: {"v_id", **attributes}."""
    for block in result or []:
        if isinstance(block, dict) and key in block:
            out = []
            for v in block[key] or []:
                if isinstance(v, dict) and "attributes" in v:
                    # TigerGraph names projected attributes "P.name" and
                    # accumulators "@acc"; tools use the bare names.
                    attrs = {_bare(k): x for k, x in v["attributes"].items()}
                    out.append({"v_id": v.get("v_id"), **attrs})
                else:
                    out.append(v)
            return out
    return []


def _attrs(v):
    return v.get("attributes", v) if isinstance(v, dict) else v


def _clip(s, n):
    s = s or ""
    return s if len(s) <= n else s[:n] + " …"


def _event_line(a, fields=("competitors", "nations")):
    bits = [f"{a.get('doc_id')}", f"{a.get('year')} {a.get('season')}", a.get("sport", ""),
            a.get("event_name", "")]
    for f in fields:
        v = a.get(f)
        bits.append(f"{f}={v if v is not None and v != -1 else 'n/a'}")
    bits.append(f"gold={a.get('gold') or 'n/a'}")
    bits.append(f"silver={a.get('silver') or 'n/a'}")
    bits.append(f"bronze={a.get('bronze') or 'n/a'}")
    return " | ".join(str(b) for b in bits)


def _body_without_tables(text, limit):
    """Event article prose: drop the infobox and table lines."""
    parts = text.split("\n\n", 1)
    body = parts[1] if text.startswith("[Infobox") and len(parts) > 1 else text
    out = []
    for line in body.split("\n"):
        if line.count("|") >= 2 or line.strip() == "Results table":
            continue
        out.append(line)
    return _clip(re.sub(r"\n{3,}", "\n\n", "\n".join(out)).strip(), limit)


def best_passages(text, query_tokens, budget=1800, window=1):
    """Paragraphs of `text` with the most query tokens, in document order."""
    paras = []
    for p in re.split(r"\n\s*\n|\n(?=[A-Z][^\n]{0,60}\n)", text):
        if not p.strip():
            continue
        if len(p) <= 500:
            paras.append(p)
            continue
        # long block (an infobox run into prose, or one long paragraph): rank
        # infobox lines and sentences separately, so a fact deep inside it is
        # not lost when the block is clipped
        for line in p.split("\n"):
            if len(line) <= 500:
                if line.strip():
                    paras.append(line)
            else:
                paras += [s for s in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])", line) if s.strip()]
    qs = set(query_tokens)
    scored = []
    for i, p in enumerate(paras):
        toks = search_tokens(p)
        hit = len(qs & set(toks))
        if hit:
            scored.append((hit, -i, i))
    scored.sort(reverse=True)
    keep = set()
    used = 0
    for hit, _, i in scored:
        for j in range(max(0, i - window), min(len(paras), i + window + 1)):
            if j not in keep:
                keep.add(j)
                used += len(paras[j])
        if used >= budget:
            break
    if not keep:
        return _clip(text, budget)
    return _clip("\n".join(paras[j].strip() for j in sorted(keep)), budget)


class Tools:
    """One instance per question run; `trace_hook` records every TG call."""

    def __init__(self, tg, trace_hook):
        self.tg = tg
        self.trace_hook = trace_hook       # fn(tool_name, entry) -> None
        self.seen_docs = set()             # doc_ids shown to the LLM (for citations)
        # (keys, doc_ids): the documents behind one structured result row. If
        # the final answer names every key of a row, its documents are cited
        # (see Agent._finalise). Keys are entity names, NOCs, event names, years.
        self.evidence = []

    def q(self, tool, query, params):
        try:
            result, entry = self.tg.run(query, params)
        except RuntimeError as e:
            if hasattr(e, "entry"):
                self.trace_hook(tool, e.entry)
            raise
        self.trace_hook(tool, entry)
        return result

    # ------------------------------------------------------------------ events
    def _events(self, tool, sport="", year=0, season="", gender=""):
        res = self.q(tool, "events_by", {"sport_key": resolve_sport(sport), "yr": int(year or 0),
                                         "season": (season or "").title(), "gender": gender or ""})
        return [_attrs(v) for v in _rows(res, "R")]

    def find_events(self, sport="", event="", year=0, season="", sort_by="", limit=60):
        """Events of a Games / sport, optionally narrowed to a described event."""
        tool = "find_events"
        gender = ""
        if event:
            et = set(event_tokens(event))
            gender = "women" if "women" in et else "men" if "men" in et else "mixed" if "mixed" in et else ""
        rows = self._events(tool, sport, year, season, gender)
        note = ""
        if event and rows:
            names = sorted({r["event_name"] for r in rows})
            best, quality = match_names(event, names, resolve_sport(sport))
            if best:
                rows = [r for r in rows if r["event_name"] in best]
                if quality != "exact":
                    note = (f"Closest event name(s) to '{event}': {best}. Not an exact match - check that "
                            "this is the event asked about before using it.")
            else:
                note = f"No event name matched '{event}'. Event names available: " + "; ".join(names[:80])
                rows = []
        if not rows and not note:
            note = ("No events in the graph for these filters "
                    f"(sport={sport or 'any'}, year={year or 'any'}, season={season or 'any'}).")
        if sort_by in ("nations", "competitors"):
            rows.sort(key=lambda r: (r.get(sort_by) if r.get(sort_by, -1) >= 0 else 10 ** 9))
        else:
            rows.sort(key=lambda r: (r.get("year", 0), r.get("event_name", "")))
        lines = []
        for r in rows[:limit]:
            self.seen_docs.add(r["doc_id"])
            lines.append(_event_line(r))
            keys = [r["event_name"]] if year else [r["event_name"], str(r.get("year", ""))]
            self.evidence.append((keys, [r["doc_id"]]))
        out = {"matched_events": len(rows), "rows": lines}
        if len(rows) > limit:
            out["truncated"] = f"showing {limit} of {len(rows)}"
        if sort_by in ("nations", "competitors") and rows:
            valid = [r for r in rows if r.get(sort_by, -1) >= 0]
            if valid:
                lo = min(r[sort_by] for r in valid)
                hi = max(r[sort_by] for r in valid)
                out[f"min_{sort_by}"] = {"value": lo, "events": [f"{r['event_name']} ({r['doc_id']})"
                                                                 for r in valid if r[sort_by] == lo]}
                out[f"max_{sort_by}"] = {"value": hi, "events": [f"{r['event_name']} ({r['doc_id']})"
                                                                 for r in valid if r[sort_by] == hi]}
        if note:
            out["note"] = note
        return out

    def event_trend(self, sport, event, season="Summer", from_year=0, to_year=0):
        """Every edition of one event across Games, with max / min computed."""
        tool = "event_trend"
        sk = resolve_sport(sport)
        res = self.q(tool, "series_list", {"sport_key": sk, "season": (season or "").title()})
        series = [_attrs(v) for v in _rows(res, "R")]
        labels = {s["label"].split(" | ")[1]: s["series_key"] for s in series}
        best, quality = match_names(event, list(labels), sk)
        if not best:
            return {"note": f"No event series matched '{event}' in sport '{sport}'.",
                    "available": sorted(labels)[:80]}
        keys = [labels[b] for b in best]
        res = self.q(tool, "series_events", {"series_keys": keys})
        rows = sorted((_attrs(v) for v in _rows(res, "R")), key=lambda r: r["year"])
        if from_year:
            rows = [r for r in rows if r["year"] >= int(from_year)]
        if to_year:
            rows = [r for r in rows if r["year"] <= int(to_year)]
        out = {"series": best, "match": quality, "editions_in_corpus": [r["year"] for r in rows],
               "rows": [_event_line(r) for r in rows]}
        for r in rows:
            self.seen_docs.add(r["doc_id"])
            self.evidence.append(([str(r["year"])], [r["doc_id"]]))
        for f in ("nations", "competitors"):
            valid = [r for r in rows if r.get(f, -1) >= 0]
            if valid:
                hi = max(r[f] for r in valid)
                lo = min(r[f] for r in valid)
                out[f"max_{f}"] = {"value": hi, "years": [r["year"] for r in valid if r[f] == hi]}
                out[f"min_{f}"] = {"value": lo, "years": [r["year"] for r in valid if r[f] == lo]}
        missing = [r["year"] for r in rows if r.get("nations", -1) < 0]
        if missing:
            out["editions_without_nations_figure"] = missing
        return out

    def medal_table(self, sport="", year=0, season="", medal="gold"):
        tool = "medal_table"
        res = self.q(tool, "medal_table", {"sport_key": resolve_sport(sport), "yr": int(year or 0),
                                           "season": (season or "").title(), "medal": medal or ""})
        scanned = 0
        for b in res or []:
            if "events_scanned" in b:
                scanned = b["events_scanned"]
        rows = sorted((r for r in _rows(res, "N")), key=lambda r: (-r.get("medals", 0), str(r.get("code") or r.get("v_id"))))
        out_rows = []
        for r in rows:
            evs = sorted(r.get("events", []))
            for e in evs:
                self.seen_docs.add(e.split(" | ")[-1])
            self.evidence.append(([str(r.get("code") or r.get("v_id"))], [e.split(" | ")[-1] for e in evs]))
            out_rows.append({"noc": r.get("code") or r.get("v_id"), "count": r.get("medals"),
                             "events": evs if len(rows) <= 12 or r is rows[0] else evs[:3]})
        return {"events_scanned": scanned, "medal": medal or "all", "table": out_rows[:25]}

    def top_athletes(self, year=0, season="", sport="", medal="gold", min_count=2):
        tool = "top_athletes"
        res = self.q(tool, "top_athletes", {"yr": int(year or 0), "season": (season or "").title(),
                                            "sport_key": resolve_sport(sport), "medal": medal or "",
                                            "min_count": int(min_count or 2)})
        rows = sorted(_rows(res, "P"), key=lambda r: (-r.get("medals", 0), str(r.get("name") or r.get("v_id"))))
        out = []
        for r in rows[:40]:
            evs = sorted(r.get("events", []))
            for e in evs:
                self.seen_docs.add(e.split(" | ")[-1])
            self.evidence.append(([r.get("name") or ""], [e.split(" | ")[-1] for e in evs]))
            out.append({"athlete": r.get("name"), "count": r.get("medals"), "events": evs})
        return {"athletes": out, "note": "Individual events only (team medal strings are not split)."}

    def repeat_champions(self, sport="", season="", min_wins=2):
        tool = "repeat_champions"
        res = self.q(tool, "repeat_champions", {"sport_key": resolve_sport(sport),
                                                "season": (season or "").title(),
                                                "min_wins": int(min_wins or 2)})
        out = []
        for r in _rows(res, "P"):
            for ev in r.get("events", []):
                years = sorted(r.get("years", {}).get(ev, []))
                docs = sorted(r.get("docs", {}).get(ev, []))
                self.seen_docs.update(docs)
                self.evidence.append(([r.get("name") or ""], docs))
                out.append({"athlete": r.get("name"), "event": ev, "years": years, "docs": docs})
        out.sort(key=lambda x: (x["event"], x["athlete"]))
        return {"repeat_champions": out,
                "note": "Gold medals in individual events, grouped by event series across Games."}

    def games_neighbors(self, year, season):
        tool = "games_neighbors"
        res = self.q(tool, "games_neighbors", {"yr": int(year), "season": (season or "").title()})
        out = {}
        for b in res or []:
            for k, v in b.items():
                out[k] = [f"{_attrs(x)['year']} {_attrs(x)['season']}" for x in v]
        if not out.get("edition"):
            out["note"] = f"No {year} {season} Games in the graph."
        return out

    # ---------------------------------------------------------------- athletes
    def athlete_record(self, name):
        tool = "athlete_record"
        k = name_key(name)
        if not k:
            return {"note": "empty name"}
        pattern = "%" + "%".join(k.split()) + "%"
        compact = "%" + compact_key(name) + "%"
        res = self.q(tool, "athlete_search", {"name_pattern": pattern, "compact_pattern": compact})
        found = sorted(_rows(res, "Q"), key=lambda a: (a.get("name", ""), a.get("v_id", "")))
        ids = [a.get("v_id") or name_key(a.get("name", "")) for a in found][:12]
        res = self.q(tool, "athlete_record", {"athlete_ids": ids or ["__none__"],
                                              "compact_pattern": compact if len(compact_key(name)) >= 6 else ""})
        events = sorted(_rows(res, "R"), key=lambda r: (r.get("year", 0), r.get("event_name", "")))
        lines = []
        for r in events:
            self.seen_docs.add(r["doc_id"])
            lines.append(" | ".join(str(x) for x in (r["doc_id"], r.get("year"), r.get("season"), r.get("sport"),
                                                     r.get("event_name"), "; ".join(r.get("athlete_result", [])))))
        srcs = [_attrs(s) for s in _rows(res, "S")]
        for s in srcs:
            self.seen_docs.add(s["doc_id"])
        return {"athletes_matched": [a.get("name") for a in found],
                "results": lines,
                "source_records_mentioning": [_source_line(s) for s in
                                              sorted(srcs, key=lambda s: s.get("published_utc", ""))],
                "note": "Team medals are found by name inside the team's medal string."}

    # ------------------------------------------------------------- LA evidence
    def event_evidence(self, doc_id="", sport="", event="", year=0, season=""):
        """Event record + article prose + every linked source record, by time."""
        tool = "event_evidence"
        ids = [doc_id] if doc_id else []
        if not ids:
            if not event:
                return {"note": "give doc_id, or sport + event + year"}
            found = self.find_events(sport=sport, event=event, year=year, season=season)
            ids = [ln.split(" | ")[0] for ln in found.get("rows", [])][:3]
            if not ids:
                return {"note": found.get("note", "event not found"), "searched": found}
        res = self.q(tool, "event_dossier", {"event_ids": ids})
        evs = [_attrs(v) for v in _rows(res, "E")]
        srcs = sorted(_rows(res, "S"), key=lambda s: s.get("published_utc", ""))
        res2 = self.q(tool, "get_documents", {"ids": [e["doc_id"] for e in evs]})
        texts = {_attrs(d)["doc_id"]: _attrs(d).get("text", "") for d in _rows(res2, "D")}
        out = {"events": []}
        for e in evs:
            self.seen_docs.add(e["doc_id"])
            out["events"].append({
                "record": _event_line(e),
                "venue": e.get("venue"), "date": e.get("date_text"),
                "article_text": _body_without_tables(texts.get(e["doc_id"], ""),
                                                     2600 if e.get("synthetic") else 1800)})
        for s in srcs:
            self.seen_docs.add(s["doc_id"])
        out["source_records"] = [_source_line(s) for s in srcs]
        if not srcs:
            out["source_records_note"] = "No source records are linked to this event."
        return out

    # --------------------------------------------------------------- full text
    def search_text(self, query, doc_kind="", synthetic_only=False, k=6):
        tool = "search_text"
        toks = list(dict.fromkeys(search_tokens(query)))[:24]
        if not toks:
            return {"note": "no searchable words"}
        res = self.q(tool, "text_search", {"tokens": toks, "k": int(k or 6), "doc_kind": doc_kind or "",
                                           "synthetic_only": bool(synthetic_only)})
        hits = sorted(_rows(res, "D"), key=lambda h: (-float(h.get("score") or 0), h.get("doc_id", "")))
        if not hits:
            return {"hits": [], "note": "no document matched"}
        ids = [h["doc_id"] for h in hits]
        src_ids = [h["doc_id"] for h in hits if h.get("doc_kind") == "source_record"]
        other = [i for i in ids if i not in src_ids][:4]
        texts = {}
        if other:
            res2 = self.q(tool, "get_documents", {"ids": other})
            texts = {_attrs(d)["doc_id"]: _attrs(d).get("text", "") for d in _rows(res2, "D")}
        srcs = {}
        if src_ids:
            res3 = self.q(tool, "get_sources", {"ids": src_ids})
            srcs = {s["doc_id"]: s for s in _rows(res3, "Rs")}
        out = []
        per = max(700, 3600 // max(1, len(other)))
        for h in hits:
            d = h["doc_id"]
            self.seen_docs.add(d)
            item = {"doc_id": d, "title": h.get("title"), "kind": h.get("doc_kind"),
                    "score": round(h.get("score", 0), 2)}
            if d in srcs:
                item["record"] = _source_line(srcs[d])
                if srcs[d].get("events"):
                    item["linked_events"] = srcs[d]["events"]
            elif d in texts:
                item["passages"] = best_passages(texts[d], toks, budget=per)
            out.append(item)
        return {"hits": out}

    def read_document(self, doc_id, focus=""):
        tool = "read_document"
        res = self.q(tool, "get_documents", {"ids": [doc_id]})
        rows = _rows(res, "D")
        if not rows:
            return {"note": f"no document {doc_id}"}
        d = _attrs(rows[0])
        self.seen_docs.add(doc_id)
        text = d.get("text", "")
        if focus:
            body = best_passages(text, search_tokens(focus), budget=3500)
        else:
            body = _clip(text, 3500)
        return {"doc_id": doc_id, "title": d.get("title"), "text": body}

    # ------------------------------------------------------ films / politicians
    def film_search(self, director="", title=""):
        tool = "film_search"
        dp = "%" + "%".join(name_key(director).split()) + "%" if director else ""
        tp = "%" + "%".join(name_key(title).split()) + "%" if title else ""
        res = self.q(tool, "film_search", {"director_pattern": dp, "title_pattern": tp})
        films = sorted((_attrs(f) for f in _rows(res, "R")), key=lambda f: (f.get("year", 0), f.get("title", "")))
        lines = []
        for f in films[:60]:
            self.seen_docs.add(f["doc_id"])
            ratio = f.get("gross_to_budget", -1)
            lines.append(" | ".join(str(x) for x in (
                f["doc_id"], f.get("title"), f.get("year"), f"director={f.get('director')}",
                f"budget={f.get('budget_raw') or 'n/a'}", f"gross={_clip(f.get('gross_raw') or 'n/a', 60)}",
                f"gross/budget={ratio if ratio and ratio > 0 else 'n/a'}")))
        return {"films_with_own_article": lines,
                "note": "gross/budget uses the low end of any range. A film missing here has no article "
                        "of its own; search_text may still find it mentioned elsewhere."}

    def office_search(self, person="", office=""):
        tool = "office_search"
        hp = "%" + "%".join(name_key(person).split()) + "%" if person else ""
        op = "%" + "%".join(name_key(office).split()) + "%" if office else ""
        res = self.q(tool, "office_search", {"holder_pattern": hp, "office_pattern": op})
        def fmt(t):
            self.seen_docs.add(t["doc_id"])
            return " | ".join(str(x) for x in (t["doc_id"], t.get("holder"), t.get("office"),
                                               f"{t.get('term_start')} – {t.get('term_end') or 'present'}",
                                               f"duration={t.get('duration') or 'n/a'}",
                                               f"predecessor={t.get('predecessor')}",
                                               f"successor={t.get('successor')}", t.get("extra", "")))
        terms = [_attrs(t) for t in _rows(res, "terms")]
        nb = [_attrs(t) for t in _rows(res, "neighbour_terms")]
        ids = {t["term_id"] for t in terms}
        return {"terms": [fmt(t) for t in sorted(terms, key=lambda t: (t["holder"], t["slot"]))][:30],
                "terms_of_predecessors_and_successors":
                    [fmt(t) for t in sorted(nb, key=lambda t: (t["holder"], t["slot"])) if t["term_id"] not in ids][:30]}


def _source_line(s):
    s = _attrs(s)
    return {"doc_id": s.get("doc_id"), "published": s.get("published_local"),
            "published_utc": s.get("published_utc"), "source": s.get("source"),
            "authority_hint": f"{s.get('authority_rank')} {s.get('authority')}",
            "caution_words": s.get("caution_flags") or "",
            "content": s.get("content"),
            **({"linked_via": s.get("linked_via")} if s.get("linked_via") else {})}


# Tool catalogue shown to the LLM: name -> (signature, purpose)
CATALOGUE = {
    "find_events": ("sport?, event?, year?, season?, sort_by? ('nations'|'competitors')",
                    "Olympic event records (competitors, nations, medallists with NOC) for a sport / Games, "
                    "optionally narrowed to one described event. With sort_by it also returns the min and max."),
    "event_trend": ("sport, event, season, from_year?, to_year?",
                    "One event across every Games edition in the corpus (nations, competitors, medallists), "
                    "with the max / min editions computed."),
    "medal_table": ("sport?, year?, season?, medal? ('gold'|'silver'|'bronze'|'' for all)",
                    "Medal counts by NOC over the matching events, with the events behind each count."),
    "top_athletes": ("year?, season?, sport?, medal?, min_count?",
                     "Athletes with at least min_count medals of a colour (individual events)."),
    "repeat_champions": ("sport?, season?, min_wins?",
                         "Athletes who won the same individual event at min_wins or more Games, with years."),
    "athlete_record": ("name (full or surname)",
                       "Every medal / result the graph records for athletes matching the name, including team "
                       "events, plus LA 2028 source records that mention them."),
    "games_neighbors": ("year, season",
                        "The Games editions immediately before / after, same season and any season."),
    "event_evidence": ("doc_id? | sport + event + year",
                       "One event's record and article text, plus every LA 2028 source record linked to it "
                       "(source, publication time, authority hint, content), sorted by publication time."),
    "search_text": ("query, doc_kind? ('source_record'|'olympic_event'|'film'|'officeholder'|'person'|...), "
                    "synthetic_only?",
                    "BM25 full-text search over all 3,530 documents (stored in TigerGraph). Returns the best "
                    "passages. Use for 'why' questions, facts only stated in prose, records referred to by "
                    "date or claim, and anything the structured tools miss."),
    "read_document": ("doc_id, focus?", "Read a document (or its passages most relevant to `focus`)."),
    "film_search": ("director?, title?",
                    "Films that have their own article: year, director, budget, gross, gross/budget ratio."),
    "office_search": ("person?, office?",
                      "Officeholder terms (office, dates, duration, predecessor, successor) and the terms of "
                      "the people before and after."),
}

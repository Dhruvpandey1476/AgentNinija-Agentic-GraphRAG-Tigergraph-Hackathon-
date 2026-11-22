"""corpus.jsonl -> typed graph records. Deterministic: no LLM, no network.

Every document becomes a Document vertex. On top of that, documents whose
text opens with a recognised infobox are lifted into typed vertices:

  [Infobox Olympic event]  -> Event (+ Games, Sport, EventSeries, Athlete, Noc)
  [Infobox film]           -> Film (+ Person for each director)
  [Infobox officeholder]   -> OfficeTerm per numbered office (+ Person)
  LA 2028 source records   -> SourceRecord (source, published time, authority
                              hint), linked to the events and athletes it names

Nothing here knows about any question. The rules are about document formats.
"""
import json
import math
import re
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone

from r2.text import (MONTHS, compact_key, event_key, event_tokens, fold,
                     name_key, search_tokens)


# --------------------------------------------------------------------------
# infobox helpers
# --------------------------------------------------------------------------

def parse_infobox(text: str):
    """-> (kind, {key: value}, body). kind is the lowercased infobox name."""
    m = re.match(r"\[infobox ([^\]]+)\]\n", text, re.I)
    if not m:
        return None, {}, text
    head, _, body = text.partition("\n\n")
    box = {}
    for line in head.split("\n")[1:]:
        if line.lower().startswith("[infobox"):
            break                      # a second, stacked infobox: not ours
        mm = re.match(r"\s+([\w/\-]+):\s*(.*)$", line)
        if mm:
            box[mm.group(1)] = mm.group(2).strip()
    return m.group(1).strip().lower(), box, body


def to_int(v):
    if v is None:
        return -1
    m = re.search(r"\d[\d,]*", str(v))
    if not m:
        return -1
    try:
        return int(m.group(0).replace(",", ""))
    except ValueError:
        return -1


# --------------------------------------------------------------------------
# Olympic events
# --------------------------------------------------------------------------

TITLE_RE = re.compile(r"^(?P<sport>.+?) at the (?P<year>\d{4}) (?P<season>Summer|Winter) Olympics"
                      r"(?: [–-] (?P<event>.+))?$")


def is_team_event(event_name: str, medal_str: str) -> bool:
    toks = set(event_tokens(event_name))
    if toks & {"team", "relay", "doubles", "pairs", "pair", "four", "eight", "double", "quadruple",
               "tournament", "duet", "madison", "fours", "duo", "crew", "group", "synchronized",
               "synchronised", "coxless", "coxed", "sculls", "two", "trio", "x"}:
        # 'single sculls' is an individual event
        if "single" in toks:
            return False
        return True
    if medal_str and ("," in medal_str or " and " in medal_str or "cox:" in medal_str):
        return True
    # several names run together without a separator: 'Riku Miuraand Ryuichi'
    # or 'Emanuel RiederSimon Kainzwaldner' (but not 'McKernan', 'DeGrasse')
    if medal_str and re.search(r"[a-zà-ÿ](?<!Mc)(?<!Mac)(?<!De)(?<!Di)(?<!La)(?<!Le)[A-ZÀ-Þ]",
                               medal_str):
        return True
    return False


def parse_event(doc, box, body):
    m = TITLE_RE.match(doc["title"])
    games_raw = box.get("games", "")
    gm = re.match(r"(\d{4}) (Summer|Winter)", games_raw)
    if m:
        sport, year, season = m.group("sport"), int(m.group("year")), m.group("season")
        event_name = m.group("event") or box.get("event", "")
    elif gm:
        sport, year, season = "", int(gm.group(1)), gm.group(2)
        event_name = box.get("event", "")
    else:
        return None
    if gm and int(gm.group(1)) != year:
        year, season = int(gm.group(1)), gm.group(2)
    games_id = f"{year}-{season.lower()}"
    toks = event_tokens(event_name)
    gender = "women" if "women" in toks else "men" if "men" in toks else "mixed" if "mixed" in toks else ""

    medals = []  # (medal, name, noc)
    for colour in ("gold", "silver", "bronze"):
        for suffix in ("", "2", "3"):
            name = box.get(colour + suffix)
            if not name:
                continue
            noc = (box.get(f"{colour}NOC{suffix}") or box.get(f"{colour}{suffix}NOC") or "").strip()
            medals.append((colour, name.strip(), noc))

    team = is_team_event(event_name, box.get("gold", ""))
    return {
        "doc_id": doc["doc_id"],
        "title": doc["title"],
        "sport": sport,
        "event_name": event_name,
        "infobox_event": box.get("event", ""),
        "event_key": event_key(event_name),
        "gender": gender,
        "team_event": team,
        "games_id": games_id,
        "year": year,
        "season": season,
        "venue": box.get("venue") or box.get("venues") or box.get("location") or "",
        "date": box.get("date") or box.get("dates") or "",
        "competitors": to_int(box.get("competitors")),
        "nations": to_int(box.get("nations")),
        "teams": to_int(box.get("teams")),
        "win_value": box.get("win_value", ""),
        "medals": medals,
        "synthetic": bool(doc.get("synthetic")),
        "series_key": f"{season.lower()}|{name_key(sport)}|{event_key(event_name)}",
        "results": parse_results_table(body) if doc.get("synthetic") else [],
    }


def parse_results_table(body):
    """Synthetic LA 2028 articles carry a clean 'Rank | Athlete | Nation | ...'
    table. Wikipedia tables are too irregular to trust, so only these are read."""
    rows = []
    lines = body.split("\n")
    for i, line in enumerate(lines):
        if line.strip() == "Results table" and i + 1 < len(lines):
            header = [h.strip().lower() for h in lines[i + 1].split("|")]
            if "athlete" not in header:
                continue
            ai = header.index("athlete")
            ni = header.index("nation") if "nation" in header else -1
            for row in lines[i + 2:]:
                if "|" not in row:
                    break
                cells = [c.strip() for c in row.split("|")]
                if len(cells) <= ai:
                    continue
                rows.append({
                    "rank": cells[0],
                    "athlete": cells[ai],
                    "noc": cells[ni] if 0 <= ni < len(cells) else "",
                    "mark": cells[-1] if len(cells) > max(ai, ni) + 1 else "",
                })
    return rows


# --------------------------------------------------------------------------
# films
# --------------------------------------------------------------------------

_MULT = {"thousand": 1e3, "million": 1e6, "billion": 1e9, "crore": 1e7, "lakh": 1e5, "m": 1e6, "bn": 1e9}


def parse_money(raw: str):
    """'$11 million' -> (11e6, 'USD'); '$100–120 million' -> (100e6, 'USD');
    '15 crore' -> (1.5e8, 'INR'). The LOW end of a range is used and the raw
    string is always kept, so the agent can say when a figure is a range."""
    if not raw:
        return None, ""
    s = raw.replace(" ", " ")
    cur = "USD" if "$" in s else "GBP" if "£" in s else "EUR" if "€" in s else \
        "INR" if ("₹" in s or "crore" in s.lower() or "lakh" in s.lower()) else \
        "JPY" if "¥" in s else ""
    m = re.search(r"(\d[\d,]*(?:\.\d+)?)\s*(?:[–\-to]+\s*[$£€₹]?\s*\d[\d,]*(?:\.\d+)?)?\s*"
                  r"(thousand|million|billion|crore|lakh|bn\b|m\b)?", s, re.I)
    if not m:
        return None, cur
    try:
        val = float(m.group(1).replace(",", ""))
    except ValueError:
        return None, cur
    mult = (m.group(2) or "").lower()
    val *= _MULT.get(mult, 1)
    return val, cur


def split_people(s: str):
    """Infobox name lists are concatenated ('Joel CoenEthan Coen'); split on a
    lower->Upper boundary, and on commas / ' and '."""
    if not s:
        return []
    parts = re.split(r",|;| and |\(|\)", s)
    out = []
    for p in parts:
        for q in re.split(r"(?<=[a-z\.])(?=[A-Z][a-z])", p):
            q = q.strip()
            if len(q) > 2 and not re.match(r"^(Mc|Mac|De|Di|La|Le|Van|Von)$", q):
                out.append(q)
    # re-join prefixes the split broke apart ('Mc' + 'Kernan')
    return out


def parse_film(doc, box):
    year = None
    for k in ("released", "release_date"):
        m = re.search(r"(1[89]\d\d|20\d\d)", box.get(k, ""))
        if m:
            year = int(m.group(1))
            break
    if year is None:
        m = re.search(r"\((\d{4}) film\)", doc["title"])
        year = int(m.group(1)) if m else -1
    bval, bcur = parse_money(box.get("budget", ""))
    gval, gcur = parse_money(box.get("gross", ""))
    ratio = round(gval / bval, 3) if (bval and gval and bcur == gcur) else -1.0
    return {
        "doc_id": doc["doc_id"],
        "title": re.sub(r"\s*\((?:\d{4} )?(?:[A-Za-z ]+ )?film\)$", "", doc["title"]),
        "year": year,
        "director": box.get("director", ""),
        "directors": split_people(box.get("director", "")),
        "budget_raw": box.get("budget", ""),
        "gross_raw": box.get("gross", ""),
        "budget": bval if bval is not None else -1.0,
        "gross": gval if gval is not None else -1.0,
        "currency": bcur or gcur,
        "gross_to_budget": ratio,
        "starring": box.get("starring", ""),
        "country": box.get("country", ""),
    }


# --------------------------------------------------------------------------
# officeholders
# --------------------------------------------------------------------------

def parse_date(s):
    if not s:
        return None
    s = re.sub(r"\[.*?\]", "", s).strip()
    for fmt in ("%B %d, %Y", "%d %B %Y", "%Y-%m-%d", "%B %Y", "%Y"):
        try:
            return datetime.strptime(s, fmt)
        except ValueError:
            pass
    m = re.search(r"([A-Z][a-z]+ \d{1,2}, \d{4})|(\d{1,2} [A-Z][a-z]+ \d{4})|(\d{4})", s)
    if m:
        g = m.group(0)
        for fmt in ("%B %d, %Y", "%d %B %Y", "%Y"):
            try:
                return datetime.strptime(g, fmt)
            except ValueError:
                pass
    return None


def parse_officeholder(doc, box):
    """One OfficeTerm per office slot. Slot 0 is the unsuffixed keys; slot n
    the keys ending in n (order1, term_start1, predecessor1 ...). As in
    Wikipedia's template, a slot with no office label continues the office
    of the slot above it."""
    holder = doc["title"]
    slots = defaultdict(dict)
    for k, v in box.items():
        m = re.match(r"^([a-z_/]+?)(\d*)$", k, re.I)
        if m:
            slots[int(m.group(2) or 0)][m.group(1).lower()] = v
    terms, last_office = [], ""
    for idx in sorted(slots):
        sl = slots[idx]
        office = sl.get("office") or sl.get("order") or sl.get("title") or ""
        if not office:
            for k, v in sl.items():
                if k.startswith("constituency"):
                    office = f"Member of {sl.get('parliament', '')} Parliament for {v}".replace("  ", " ")
        if not office and "jr/sr" in sl:
            office = f"{sl['jr/sr']} from {sl.get('state', '')}".strip()
        if not office and sl.get("district"):
            office = f"Representative for {sl['district']}" + (f", {sl['state']}" if sl.get("state") else "")
        office = office or last_office
        last_office = office
        if not any(k in sl for k in ("term_start", "term_end", "predecessor", "successor")):
            continue
        start, end = parse_date(sl.get("term_start", "")), parse_date(sl.get("term_end", ""))
        dur = ""
        if start and end:
            days = (end - start).days
            dur = f"{days} days (~{days / 365.25:.2f} years)"
        terms.append({
            "term_id": f"{doc['doc_id']}#{idx}",
            "doc_id": doc["doc_id"],
            "holder": holder,
            "office": office,
            "slot": idx,
            "term_start": sl.get("term_start", ""),
            "term_end": sl.get("term_end", ""),
            "start_year": start.year if start else -1,
            "end_year": end.year if end else -1,
            "duration": dur,
            "predecessor": sl.get("predecessor", ""),
            "successor": sl.get("successor", ""),
            "extra": "; ".join(f"{k}={v}" for k, v in sl.items()
                               if k in ("president", "governor", "lieutenant", "deputy", "monarch",
                                        "prime_minister", "state", "district", "alongside")),
        })
    return terms


# --------------------------------------------------------------------------
# LA 2028 source records
# --------------------------------------------------------------------------

def parse_published(s):
    """'2028-07-23 21:09 PDT (UTC−07:00)' -> ('2028-07-24T04:09Z', local str)."""
    m = re.search(r"(\d{4}-\d{2}-\d{2}) (\d{2}:\d{2}).*?UTC([+\-−])(\d{2}):(\d{2})", s)
    if not m:
        return "", s
    local = datetime.strptime(f"{m.group(1)} {m.group(2)}", "%Y-%m-%d %H:%M")
    sign = -1 if m.group(3) in "-−" else 1
    off = timedelta(hours=int(m.group(4)), minutes=int(m.group(5))) * sign
    utc = (local - off).replace(tzinfo=timezone.utc)
    return utc.strftime("%Y-%m-%dT%H:%MZ"), s.strip()


# Authority is a property of WHO published a record, read from its "Source:"
# line. It is a hint to the agent, not a verdict: the agent still reads the
# content (a signed record can be superseded by a later signed record).
AUTHORITY_RULES = [   # checked in this order; first match wins
    (1, "unverified", r"blog|\bfans?\b|spectator|volunteer|social media|voice note|notebook|rumou?r"),
    (5, "official-signed", r"signed|certified|certificate|jury|binding|official timing|transfer notice|"
                           r"approved"),
    (3, "operational-record", r"scoreboard|control desk|access system|security desk|ticketing|automated|"
                              r"registration system|registration database|entry list|timing contractor"),
    (2, "secondary-media", r"news|bulletin|newsletter|headline|aggregator|third-party|tourism|"
                           r"analytics|memo|media feed|press"),
    (4, "official", r"\bLA28\b|federation|games operations|competition operations|race director|"
                    r"delegation|operations|inspector|referee|judge|official|committee|planning office"),
]
PROVISIONAL_MARKERS = (r"provisional|(?<!replaces )draft|subject to change|projected|estimate|approx|i'd say|"
                       r"under review|could not be verified|unverified|legacy format|not recorded|no data|"
                       r"could neither confirm")


def authority_of(source: str):
    for rank, label, pat in AUTHORITY_RULES:
        if re.search(pat, source, re.I):
            return rank, label
    return 2, "secondary-media"


def parse_source_record(doc):
    text = doc["text"]
    body = text.split("]\n\n", 1)[-1] if text.startswith("[Synthetic") else text
    src = re.search(r"^Source:\s*(.+)$", body, re.M)
    pub = re.search(r"^Published:\s*(.+)$", body, re.M)
    content = re.sub(r"^(Source|Published):.*$\n?", "", body, flags=re.M).strip()
    source = src.group(1).strip() if src else ""
    rank, label = authority_of(source)
    utc, local = parse_published(pub.group(1)) if pub else ("", "")
    flags = sorted(set(m.group(0).lower() for m in re.finditer(PROVISIONAL_MARKERS, content + " " + source, re.I)))
    return {
        "doc_id": doc["doc_id"],
        "title": doc["title"],
        "source": source,
        "published_local": local,
        "published_utc": utc,
        "authority_rank": rank,
        "authority": label,
        "caution_flags": ", ".join(flags),
        "content": content,
    }


# --------------------------------------------------------------------------
# whole corpus
# --------------------------------------------------------------------------

def is_source_record(doc):
    return doc["doc_id"].startswith("SYN-") and "\nSource:" in doc["text"] and "\nPublished:" in doc["text"]


def doc_kind(doc, kind):
    if is_source_record(doc):
        return "source_record"
    if kind == "olympic event":
        return "olympic_event"
    if kind:
        return kind.replace(" ", "_")
    return "article"


def phrase_in(needle_toks, hay_toks):
    n = len(needle_toks)
    if n == 0:
        return False
    for i in range(len(hay_toks) - n + 1):
        if hay_toks[i:i + n] == needle_toks:
            return True
    return False


def parse_corpus(path):
    docs = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    out = {k: [] for k in ("documents", "events", "films", "terms", "sources")}
    for d in docs:
        kind, box, body = parse_infobox(d["text"])
        dk = doc_kind(d, kind)
        out["documents"].append({
            "doc_id": d["doc_id"], "title": d["title"], "kind": dk,
            "synthetic": bool(d.get("synthetic")), "text": d["text"],
            "approx_tokens": int(d.get("approx_tokens") or 0),
        })
        if dk == "source_record":
            out["sources"].append(parse_source_record(d))
        elif kind == "olympic event":
            ev = parse_event(d, box, body)
            if ev:
                out["events"].append(ev)
        elif kind == "film":
            out["films"].append(parse_film(d, box))
        elif kind == "officeholder":
            out["terms"].extend(parse_officeholder(d, box))

    link_sources(out)
    out["games"] = build_games(out["events"])
    out["index"] = build_text_index(out["documents"], out["sources"])
    return out


def link_sources(out):
    """Link each source record to the events and athletes it names.

    Event link: the record's title/body contains the event's canonical name
    as a token phrase, restricted to events of the same Games (LA 2028).
    Athlete link: the record contains an athlete's full name, for any athlete
    on a 2028 podium or results table."""
    la = [e for e in out["events"] if e["year"] == 2028]
    athletes = {}
    for e in la:
        for _, name, noc in e["medals"]:
            athletes.setdefault(name_key(name), name)
        for r in e["results"]:
            athletes.setdefault(name_key(r["athlete"]), r["athlete"])
    for s in out["sources"]:
        blob = s["title"] + " . " + s["content"] + " . " + s["source"]
        toks = event_tokens(blob)
        blob_key = " " + name_key(blob) + " "
        links = []
        for e in la:
            et = event_tokens(e["event_name"])
            if not phrase_in(et, toks):
                continue
            # a short generic name ("Men's singles", "Women's individual")
            # exists in several sports: also require the sport or the venue
            if len([t for t in et if t not in ("men", "women", "mixed")]) <= 1:
                sport_ok = f" {name_key(e['sport'])} " in blob_key
                venue_ok = bool(e["venue"]) and f" {name_key(e['venue'])} " in blob_key
                if not (sport_ok or venue_ok):
                    continue
            links.append(e["doc_id"])
        links = sorted(set(links))
        names = {d: event_tokens(next(x["event_name"] for x in la if x["doc_id"] == d)) for d in links}
        s["event_ids"] = [d for d in links
                          if not any(o != d and len(names[o]) > len(names[d]) and phrase_in(names[d], names[o])
                                     for o in links)]
        hay = " " + name_key(s["title"] + " " + s["content"]) + " "
        s["athlete_ids"] = sorted(k for k in athletes if len(k.split()) >= 2 and f" {k} " in hay)
        s["athlete_names"] = {k: athletes[k] for k in s["athlete_ids"]}


def build_games(events):
    seen = {}
    for e in events:
        seen[e["games_id"]] = (e["year"], e["season"])
    # chronological order; same-year Winter before Summer (Feb vs Jul/Aug)
    order = sorted(seen.items(), key=lambda kv: (kv[1][0], 0 if kv[1][1] == "Winter" else 1))
    games = []
    for i, (gid, (y, s)) in enumerate(order):
        games.append({"games_id": gid, "year": y, "season": s, "edition_index": i})
    return games


def build_text_index(documents, sources):
    """Document-level inverted index: Term vertices + HAS_TERM(tf) edges.

    Source records get their publication date added as words ('published
    july 28 2028') so a question that refers to 'the July 28 claim' can find
    the record by date. Very long documents keep their top terms by tf-idf
    so the edge count stays bounded; rare terms (names) rank high by idf and
    survive the cut."""
    pub_words = {}
    for s in sources:
        if s["published_utc"]:
            loc = s["published_local"]
            m = re.match(r"(\d{4})-(\d{2})-(\d{2})", loc)
            if m:
                pub_words[s["doc_id"]] = f" published {MONTHS[int(m.group(2)) - 1]} {int(m.group(3))} " \
                                         f"{int(m.group(3))} {MONTHS[int(m.group(2)) - 1]} {m.group(1)} " \
                                         f"source {s['source']}"
    tf_by_doc, df = {}, Counter()
    for d in documents:
        toks = search_tokens(d["title"] + " " + d["title"] + " " + d["text"] + pub_words.get(d["doc_id"], ""))
        tf = Counter(toks)
        tf_by_doc[d["doc_id"]] = (tf, len(toks))
        df.update(tf.keys())
    n = len(documents)
    MAX_TERMS = 700
    postings = []
    lengths = {}
    for doc_id, (tf, length) in tf_by_doc.items():
        lengths[doc_id] = length
        items = list(tf.items())
        if len(items) > MAX_TERMS:
            items.sort(key=lambda kv: -(1 + math.log(kv[1])) * math.log(n / df[kv[0]]))
            items = items[:MAX_TERMS]
        for t, c in items:
            postings.append((doc_id, t, c))
    return {"df": dict(df), "postings": postings, "lengths": lengths, "n_docs": n,
            "avg_len": sum(lengths.values()) / max(1, n)}


if __name__ == "__main__":
    import sys
    sys.stdout.reconfigure(encoding="utf-8")
    g = parse_corpus(sys.argv[1])
    print({k: len(v) for k, v in g.items() if isinstance(v, list)})
    print("postings", len(g["index"]["postings"]), "terms", len(g["index"]["df"]))

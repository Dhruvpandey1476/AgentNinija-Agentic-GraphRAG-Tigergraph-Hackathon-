"""Build the graph: parse corpus.jsonl, (re)create the schema, install the
queries, load every vertex and edge, then write the graph counts.

    python -m r2.build corpus.jsonl            # everything (what build.sh runs)
    python -m r2.build corpus.jsonl --dry-run  # parse + expected counts, no TigerGraph
    python -m r2.build corpus.jsonl --skip-schema   # reload data into an existing schema
    python -m r2.build --queries-only               # reinstall queries
"""
import argparse
import hashlib
import json
import os
import re
import sys
import time
from collections import Counter

from r2 import settings
from r2.parse import parse_corpus
from r2.text import compact_key, event_key, name_key

GSQL_DIR = os.path.join(settings.ROOT, "gsql")
OUT_DIR = os.path.join(settings.ROOT, "outputs")


# --------------------------------------------------------------------------
# records -> vertex / edge lists
# --------------------------------------------------------------------------

def medal_str(medals, colour):
    return "; ".join(f"{n} ({c})" if c else n for m, n, c in medals if m == colour)


def medal_key(medals, colour):
    return "|".join(compact_key(n) for m, n, c in medals if m == colour)


def to_graph(g):
    V, E = [], []          # V: (type, id, attrs)   E: (stype, sid, etype, ttype, tid, attrs)

    for d in g["documents"]:
        V.append(("Document", d["doc_id"], {
            "title": d["title"], "doc_kind": d["kind"], "synthetic": d["synthetic"],
            "n_tokens": g["index"]["lengths"].get(d["doc_id"], 0), "text": d["text"]}))

    # full-text index
    for tok, df in g["index"]["df"].items():
        V.append(("Token", tok, {"df": df}))
    for doc_id, tok, tf in g["index"]["postings"]:
        E.append(("Document", doc_id, "HAS_TOKEN", "Token", tok, {"tf": tf}))

    # games chronology
    games = g["games"]
    for x in games:
        V.append(("Games", x["games_id"], {"year": x["year"], "season": x["season"],
                                           "edition_index": x["edition_index"]}))
    for a, b in zip(games, games[1:]):
        E.append(("Games", a["games_id"], "NEXT_GAMES", "Games", b["games_id"], {}))
    for season in ("Summer", "Winter"):
        ss = [x for x in games if x["season"] == season]
        for a, b in zip(ss, ss[1:]):
            E.append(("Games", a["games_id"], "NEXT_EDITION", "Games", b["games_id"], {}))

    # events
    series = {}
    sports = {}
    athletes = {}
    nocs = set()
    for e in g["events"]:
        sk = name_key(e["sport"]) or "unknown"
        sports[sk] = e["sport"] or "Unknown"
        series.setdefault(e["series_key"], {"sport_key": sk, "season": e["season"],
                                            "label": f"{e['sport']} | {e['event_name']} | {e['season']}",
                                            "n": 0})["n"] += 1
        V.append(("Event", e["doc_id"], {
            "title": e["title"], "sport": e["sport"], "sport_key": sk, "event_name": e["event_name"],
            "event_key": e["event_key"], "gender": e["gender"], "team_event": e["team_event"],
            "games_id": e["games_id"], "year": e["year"], "season": e["season"], "venue": e["venue"],
            "date_text": e["date"], "competitors": e["competitors"], "nations": e["nations"],
            "teams": e["teams"], "win_value": e["win_value"],
            "gold": medal_str(e["medals"], "gold"), "silver": medal_str(e["medals"], "silver"),
            "bronze": medal_str(e["medals"], "bronze"),
            "gold_key": medal_key(e["medals"], "gold"), "silver_key": medal_key(e["medals"], "silver"),
            "bronze_key": medal_key(e["medals"], "bronze"),
            "series_key": e["series_key"], "synthetic": e["synthetic"]}))
        E.append(("Document", e["doc_id"], "DESCRIBES", "Event", e["doc_id"], {}))
        E.append(("Event", e["doc_id"], "AT_GAMES", "Games", e["games_id"], {}))
        E.append(("Event", e["doc_id"], "OF_SPORT", "Sport", sk, {}))
        E.append(("Event", e["doc_id"], "IN_SERIES", "EventSeries", e["series_key"], {}))
        for medal, name, noc in e["medals"]:
            if noc:
                nocs.add(noc)
                E.append(("Event", e["doc_id"], "MEDAL_FOR", "Noc", noc, {"medal": medal, "winner": name}))
            if not e["team_event"]:
                aid = name_key(name)
                if aid:
                    athletes.setdefault(aid, name)
                    E.append(("Athlete", aid, "WON", "Event", e["doc_id"],
                              {"medal": medal, "noc": noc, "year": e["year"]}))
        for r in e["results"]:
            aid = name_key(r["athlete"])
            if aid:
                athletes.setdefault(aid, r["athlete"])
                E.append(("Athlete", aid, "COMPETED", "Event", e["doc_id"],
                          {"place": r["rank"], "noc": r["noc"], "mark": r["mark"]}))
    for sk, name in sports.items():
        V.append(("Sport", sk, {"name": name}))
    for k, s in series.items():
        V.append(("EventSeries", k, {"sport_key": s["sport_key"], "season": s["season"],
                                     "label": s["label"], "n_editions": s["n"]}))
    for noc in nocs:
        V.append(("Noc", noc, {}))

    # source records
    for s in g["sources"]:
        V.append(("SourceRecord", s["doc_id"], {
            k: s[k] for k in ("title", "source", "published_local", "published_utc", "authority_rank",
                              "authority", "caution_flags", "content")}))
        E.append(("Document", s["doc_id"], "DESCRIBES", "SourceRecord", s["doc_id"], {}))
        for ev in s["event_ids"]:
            E.append(("SourceRecord", s["doc_id"], "REPORTS_ON", "Event", ev, {}))
        for aid, name in s["athlete_names"].items():
            athletes.setdefault(aid, name)
            E.append(("SourceRecord", s["doc_id"], "MENTIONS", "Athlete", aid, {}))
    for aid, name in athletes.items():
        V.append(("Athlete", aid, {"name": name}))

    # films
    people = {}
    for f in g["films"]:
        V.append(("Film", f["doc_id"], {
            "title": f["title"], "title_key": name_key(f["title"]), "year": f["year"],
            "director": f["director"], "director_key": name_key(f["director"]),
            "budget_raw": f["budget_raw"], "gross_raw": f["gross_raw"], "budget": f["budget"],
            "gross": f["gross"], "currency": f["currency"], "gross_to_budget": f["gross_to_budget"],
            "starring": f["starring"], "country": f["country"]}))
        E.append(("Document", f["doc_id"], "DESCRIBES", "Film", f["doc_id"], {}))
        for p in f["directors"]:
            pid = name_key(p)
            if pid:
                people.setdefault(pid, p)
                E.append(("Person", pid, "DIRECTOR_OF", "Film", f["doc_id"], {}))

    # office terms
    for t in g["terms"]:
        holder = re.sub(r"\s*\(.*?\)$", "", t["holder"])
        hid = name_key(holder)
        people.setdefault(hid, holder)
        V.append(("OfficeTerm", t["term_id"], {
            "doc_id": t["doc_id"], "holder": holder, "holder_key": hid, "office": t["office"],
            "office_key": name_key(t["office"]), "slot": t["slot"], "term_start": t["term_start"],
            "term_end": t["term_end"], "start_year": t["start_year"], "end_year": t["end_year"],
            "duration": t["duration"], "predecessor": t["predecessor"], "successor": t["successor"],
            "extra": t["extra"]}))
        E.append(("Document", t["doc_id"], "DESCRIBES", "OfficeTerm", t["term_id"], {}))
        E.append(("Person", hid, "HELD", "OfficeTerm", t["term_id"], {}))
        for etype, who in (("PRECEDED_BY", t["predecessor"]), ("SUCCEEDED_BY", t["successor"])):
            pid = name_key(who)
            if pid and len(pid) < 80:
                people.setdefault(pid, who)
                E.append(("OfficeTerm", t["term_id"], etype, "Person", pid, {}))
    for pid, name in people.items():
        V.append(("Person", pid, {"name": name}))

    # an undirected edge listed twice is one edge; dedupe so counts are exact
    seen, E2 = set(), []
    for e in E:
        k = (e[0], e[1], e[2], e[3], e[4])
        if k not in seen:
            seen.add(k)
            E2.append(e)
    return V, E2


# --------------------------------------------------------------------------
# TigerGraph install + load
# --------------------------------------------------------------------------

def event_vocab(g):
    from r2.text import event_tokens
    voc = {}
    for e in g["events"]:
        voc.setdefault(name_key(e["sport"]) or "unknown", set()).update(event_tokens(e["event_name"]))
    return {k: sorted(v) for k, v in voc.items()}


def read_gsql(name):
    with open(os.path.join(GSQL_DIR, name), encoding="utf-8") as f:
        return f.read().replace("__GRAPH__", settings.TG_GRAPH)


def check(out, what):
    low = out.lower()
    bad = [w for w in ("semantic check fails", "syntax error", "failed to", "error:", "encountered \"")
           if w in low]
    if bad:
        print(out[-3000:])
        raise RuntimeError(f"{what} failed ({bad[0]})")


def install_schema(tg):
    g = settings.TG_GRAPH
    print(f"[schema] dropping graph {g} if it exists")
    try:
        print("   ", tg.gsql(f"USE GRAPH {g}\nDROP QUERY ALL")[-200:].strip())
    except Exception as e:
        print("    (no queries to drop)", str(e)[:120])
    try:
        print("   ", tg.gsql(f"DROP GRAPH {g}")[-200:].strip())
    except Exception as e:
        print("    (no graph to drop)", str(e)[:120])
    print("[schema] creating graph-local schema")
    out = tg.gsql(read_gsql("schema.gsql"))
    print(out[-1500:])
    check(out, "schema install")


def install_queries(tg):
    text = read_gsql("queries.gsql")
    t0 = time.time()
    try:
        tg.gsql(f"USE GRAPH {settings.TG_GRAPH}\nDROP QUERY ALL")
    except Exception:
        pass
    out = tg.gsql(text)
    check(out, "query creation")
    print("[queries] created; installing (compiles to C++, 1-5 min)")
    out = tg.gsql(f"USE GRAPH {settings.TG_GRAPH}\nINSTALL QUERY ALL")
    print(out[-1200:])
    check(out, "query install")
    print(f"[queries] installed in {time.time() - t0:.0f}s")


def batched_payloads(V, E, max_items=4000, max_bytes=3_000_000):
    """Yield RESTPP upsert payloads of bounded size."""
    def new():
        return {"vertices": {}, "edges": {}}, 0, 0
    p, n, size = new()
    for vt, vid, attrs in V:
        p["vertices"].setdefault(vt, {})[vid] = {k: {"value": v} for k, v in attrs.items()}
        n += 1
        size += len(vid) + sum(len(str(v)) + len(k) + 12 for k, v in attrs.items())
        if n >= max_items or size >= max_bytes:
            yield p, n
            p, n, size = new()
    if n:
        yield p, n
        p, n, size = new()
    for st, sid, et, tt, tid, attrs in E:
        p["edges"].setdefault(st, {}).setdefault(sid, {}).setdefault(et, {}).setdefault(tt, {})[tid] = \
            {k: {"value": v} for k, v in attrs.items()}
        n += 1
        size += len(sid) + len(tid) + 40
        if n >= max_items * 2 or size >= max_bytes:
            yield p, n
            p, n, size = new()
    if n:
        yield p, n


def load(tg, V, E):
    t0 = time.time()
    done, total = 0, len(V) + len(E)
    for payload, n in batched_payloads(V, E):
        for attempt in range(4):
            try:
                tg.upsert(payload)
                break
            except Exception as e:
                if attempt == 3:
                    raise
                print(f"    upsert failed ({str(e)[:120]}); retrying")
                tg.refresh_token()
                time.sleep(3 * (attempt + 1))
        done += n
        print(f"\r[load] {done:,}/{total:,}  ({time.time() - t0:.0f}s)", end="", flush=True)
    print()


def expected_counts(V, E):
    return {"vertices": dict(sorted(Counter(v[0] for v in V).items())),
            "edges": dict(sorted(Counter(e[2] for e in E).items()))}


def graph_counts(tg):
    v = tg.conn.getVertexCount("*")
    e = tg.conn.getEdgeCount("*")
    e = {k: c for k, c in e.items() if not k.startswith("PREV_")} if isinstance(e, dict) else e
    return {"vertices": dict(sorted(v.items())), "edges": dict(sorted(e.items()))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("corpus", nargs="?")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--skip-schema", action="store_true")
    ap.add_argument("--queries-only", action="store_true")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    os.makedirs(OUT_DIR, exist_ok=True)

    if args.queries_only:
        from r2.tg import TG
        install_queries(TG())
        return

    if not args.corpus:
        ap.error("corpus path required")
    t0 = time.time()
    with open(args.corpus, "rb") as f:
        digest = hashlib.sha256(f.read()).hexdigest()
    g = parse_corpus(args.corpus)
    V, E = to_graph(g)
    exp = expected_counts(V, E)
    print(f"[parse] {len(g['documents'])} documents -> {len(V):,} vertices, {len(E):,} edges "
          f"in {time.time() - t0:.1f}s")
    manifest = {"corpus": os.path.basename(args.corpus), "corpus_sha256": digest,
                "graph": settings.TG_GRAPH, "expected": exp,
                "sports": {v[1]: v[2]["name"] for v in V if v[0] == "Sport"},
                "event_vocab": event_vocab(g)}
    with open(os.path.join(OUT_DIR, "build_manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    if args.dry_run:
        print(json.dumps(exp, indent=2))
        return

    from r2.tg import TG
    tg = TG()
    if not args.skip_schema:
        install_schema(tg)
        tg.refresh_token()
    load(tg, V, E)
    if not args.skip_schema:
        install_queries(tg)
    counts = graph_counts(tg)
    counts["corpus_sha256"] = digest
    counts["graph"] = settings.TG_GRAPH
    counts["measured_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    mismatch = {k: (exp["vertices"].get(k), counts["vertices"].get(k)) for k in exp["vertices"]
                if exp["vertices"].get(k) != counts["vertices"].get(k)}
    counts["matches_expected"] = not mismatch
    with open(os.path.join(OUT_DIR, "graph_counts.json"), "w", encoding="utf-8") as f:
        json.dump(counts, f, indent=2)
    print(json.dumps(counts, indent=2))
    if mismatch:
        print("[warn] vertex counts differ from expected:", mismatch)
    print(f"[build] done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()

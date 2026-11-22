"""TEST DOUBLE ONLY: an in-memory emulation of gsql/queries.gsql.

It mirrors each installed query's semantics and JSON output shape over the
same vertex/edge lists r2.build loads, so the tools and the agent loop can be
unit-tested without a TigerGraph instance. run.sh never uses it: answers
submitted for scoring always come from the real TigerGraph (r2/tg.py).
"""
import fnmatch
import math
import os
import sys
import time
import uuid
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from r2.build import to_graph          # noqa: E402
from r2.parse import parse_corpus      # noqa: E402
from r2.tg import utc_now_iso, count_rows   # noqa: E402


def like(value, pattern):
    """GSQL LIKE: % = any run, _ = one char; case-sensitive."""
    pat = pattern.replace("[", "[[]").replace("%", "*").replace("_", "?")
    return fnmatch.fnmatchcase(value or "", pat)


def vtx(vt, vid, attrs):
    return {"v_id": vid, "v_type": vt, "attributes": dict(attrs)}


class FakeTG:
    def __init__(self, corpus_path):
        g = parse_corpus(corpus_path)
        V, E = to_graph(g)
        pk = {"Document": "doc_id", "Token": "token", "Games": "games_id", "Sport": "sport_key",
              "EventSeries": "series_key", "Event": "doc_id", "Athlete": "athlete_id", "Noc": "code",
              "SourceRecord": "doc_id", "Film": "doc_id", "Person": "person_id", "OfficeTerm": "term_id"}
        self.v = defaultdict(dict)
        for vt, vid, a in V:          # primary_id_as_attribute="true", as in the schema
            self.v[vt][vid] = {pk[vt]: vid, **a}
        self.adj = defaultdict(list)    # (vt, vid) -> [(etype, (tt, tid), attrs)]
        for st, sid, et, tt, tid, a in E:
            self.adj[(st, sid)].append((et, (tt, tid), a))
            if et in ("NEXT_EDITION", "NEXT_GAMES"):
                self.adj[(tt, tid)].append(("PREV_" + et.split("_")[1], (st, sid), a))
            else:
                self.adj[(tt, tid)].append((et, (st, sid), a))
        self.context = {"run_id": "", "qid": "", "step": None}
        self.log = []

    def nb(self, vt, vid, etypes, target):
        for et, (tt, tid), a in self.adj[(vt, vid)]:
            if et in etypes and tt == target:
                yield tid, a

    def run(self, query, params=None):
        params = dict(params or {})
        ts = utc_now_iso()
        t0 = time.perf_counter()
        result = getattr(self, "q_" + query)(**params)
        ms = int((time.perf_counter() - t0) * 1000)
        entry = {"ts": ts, "call_id": uuid.uuid4().hex[:12], "run_id": self.context.get("run_id"),
                 "qid": self.context.get("qid"), "step": None, "query": query,
                 "endpoint": f"/query/FAKE/{query}", "params": params, "rows": count_rows(result),
                 "ms": ms, "ok": True}
        self.log.append(entry)
        return result, entry

    # ------------------------------------------------------------------
    def _events(self, sport_key="", yr=0, season="", gender=""):
        for vid, a in self.v["Event"].items():
            if (not sport_key or a["sport_key"] == sport_key) and (not yr or a["year"] == yr) and \
               (not season or a["season"] == season) and (not gender or a["gender"] == gender):
                yield vid, a

    def q_events_by(self, sport_key="", yr=0, season="", gender=""):
        return [{"R": [vtx("Event", k, a) for k, a in self._events(sport_key, yr, season, gender)]}]

    def q_series_events(self, series_keys):
        out = []
        for sk in series_keys:
            for tid, _ in self.nb("EventSeries", sk, {"IN_SERIES"}, "Event"):
                out.append(vtx("Event", tid, self.v["Event"][tid]))
        return [{"R": out}]

    def q_series_list(self, sport_key="", season=""):
        return [{"R": [vtx("EventSeries", k, a) for k, a in self.v["EventSeries"].items()
                       if (not sport_key or a["sport_key"] == sport_key) and (not season or a["season"] == season)]}]

    def q_medal_table(self, sport_key="", yr=0, season="", medal="gold"):
        cnt, evs, scanned = defaultdict(int), defaultdict(set), 0
        for eid, a in self._events(sport_key, yr, season):
            scanned += 1
            for noc, ea in self.nb("Event", eid, {"MEDAL_FOR"}, "Noc"):
                if not medal or ea["medal"] == medal:
                    cnt[noc] += 1
                    evs[noc].add(f"{ea['medal']} | {a['event_name']} | {ea['winner']} | {eid}")
        return [{"events_scanned": scanned},
                {"N": [vtx("Noc", n, {"code": n, "medals": c, "events": sorted(evs[n])}) for n, c in cnt.items()]}]

    def q_top_athletes(self, yr=0, season="", sport_key="", medal="gold", min_count=2):
        cnt, evs = defaultdict(int), defaultdict(set)
        for eid, a in self._events(sport_key, yr, season):
            for aid, w in self.nb("Event", eid, {"WON"}, "Athlete"):
                if not medal or w["medal"] == medal:
                    cnt[aid] += 1
                    evs[aid].add(f"{w['medal']} | {a['sport']} | {a['event_name']} | {a['year']} | {w['noc']} | {eid}")
        return [{"P": [vtx("Athlete", k, {"name": self.v["Athlete"][k]["name"], "medals": c,
                                          "events": sorted(evs[k])}) for k, c in cnt.items() if c >= min_count]}]

    def q_repeat_champions(self, sport_key="", season="", min_wins=2):
        wins, docs = defaultdict(lambda: defaultdict(set)), defaultdict(lambda: defaultdict(set))
        for eid, a in self._events(sport_key, 0, season):
            for aid, w in self.nb("Event", eid, {"WON"}, "Athlete"):
                if w["medal"] == "gold":
                    k = f"{a['sport']} | {a['event_name']} | {a['season']}"
                    wins[aid][k].add(a["year"])
                    docs[aid][k].add(eid)
        out = []
        for aid, m in wins.items():
            reps = [k for k, ys in m.items() if len(ys) >= min_wins]
            if reps:
                out.append(vtx("Athlete", aid, {"name": self.v["Athlete"][aid]["name"], "events": reps,
                                                "years": {k: sorted(v) for k, v in m.items()},
                                                "docs": {k: sorted(v) for k, v in docs[aid].items()}}))
        return [{"P": out}]

    def q_games_neighbors(self, yr, season):
        g0 = [(k, a) for k, a in self.v["Games"].items() if a["year"] == yr and a["season"] == season]
        res = {"edition": [vtx("Games", k, a) for k, a in g0]}
        for label, et in (("next_same_season", "NEXT_EDITION"), ("prev_same_season", "PREV_EDITION"),
                          ("next_any_season", "NEXT_GAMES"), ("prev_any_season", "PREV_GAMES")):
            res[label] = [vtx("Games", t, self.v["Games"][t]) for k, _ in g0 for t, _ in self.nb("Games", k, {et}, "Games")]
        return [{k: v} for k, v in res.items()]

    def q_athlete_search(self, name_pattern, compact_pattern):
        q = []
        for k, a in self.v["Athlete"].items():
            if like(k, name_pattern):
                n = sum(1 for _ in self.nb("Athlete", k, {"WON"}, "Event"))
                q.append(vtx("Athlete", k, {"name": a["name"], "individual_medals": n}))
        t = sum(1 for k, a in self.v["Event"].items() if a["team_event"] and any(
            like(a[c], compact_pattern) for c in ("gold_key", "silver_key", "bronze_key")))
        return [{"Q": q}, {"team_events_with_name": t}]

    def q_athlete_record(self, athlete_ids, compact_pattern=""):
        how = defaultdict(set)
        for aid in athlete_ids:
            if aid not in self.v["Athlete"]:
                continue
            name = self.v["Athlete"][aid]["name"]
            for eid, w in self.nb("Athlete", aid, {"WON"}, "Event"):
                how[eid].add(f"{w['medal']} (individual, {name}, {w['noc']})")
            for eid, c in self.nb("Athlete", aid, {"COMPETED"}, "Event"):
                how[eid].add(f"results table: place {c['place']}, {c['noc']}, {c['mark']}")
        if compact_pattern:
            for eid, a in self.v["Event"].items():
                if not a["team_event"]:
                    continue
                if like(a["gold_key"], compact_pattern):
                    how[eid].add("gold (team member)")
                elif like(a["silver_key"], compact_pattern):
                    how[eid].add("silver (team member)")
                elif like(a["bronze_key"], compact_pattern):
                    how[eid].add("bronze (team member)")
        r = []
        for eid, hs in how.items():
            a = self.v["Event"][eid]
            r.append(vtx("Event", eid, {**{k: a[k] for k in ("sport", "event_name", "year", "season", "team_event",
                                                              "gold", "silver", "bronze")},
                                        "doc_id": eid, "athlete_result": sorted(hs)}))
        s = {}
        for aid in athlete_ids:
            for sid, _ in self.nb("Athlete", aid, {"MENTIONS"}, "SourceRecord"):
                s[sid] = vtx("SourceRecord", sid, {"doc_id": sid, **self.v["SourceRecord"][sid]})
        return [{"R": r}, {"S": list(s.values())}]

    def q_event_dossier(self, event_ids):
        via = defaultdict(set)
        evs = []
        for eid in event_ids:
            if eid not in self.v["Event"]:
                continue
            a = self.v["Event"][eid]
            evs.append(vtx("Event", eid, {"doc_id": eid, **a}))
            for sid, _ in self.nb("Event", eid, {"REPORTS_ON"}, "SourceRecord"):
                via[sid].add("names the event " + a["event_name"])
            for aid, _ in self.nb("Event", eid, {"WON", "COMPETED"}, "Athlete"):
                for sid, _ in self.nb("Athlete", aid, {"MENTIONS"}, "SourceRecord"):
                    via[sid].add("names athlete " + self.v["Athlete"][aid]["name"])
        s = [vtx("SourceRecord", sid, {"doc_id": sid, **self.v["SourceRecord"][sid], "linked_via": sorted(v)})
             for sid, v in via.items()]
        return [{"E": evs}, {"S": s}]

    def q_get_sources(self, ids):
        out = []
        for sid in ids:
            if sid in self.v["SourceRecord"]:
                evs = [f"{e} {self.v['Event'][e]['event_name']}" for e, _ in self.nb("SourceRecord", sid, {"REPORTS_ON"}, "Event")]
                out.append(vtx("SourceRecord", sid, {"doc_id": sid, **self.v["SourceRecord"][sid], "events": evs}))
        return [{"Rs": out}]

    def q_text_search(self, tokens, k=8, doc_kind="", synthetic_only=False):
        docs = self.v["Document"]
        n = len(docs)
        avg = sum(d["n_tokens"] for d in docs.values()) / n
        score, matched = defaultdict(float), defaultdict(set)
        for t in tokens:
            if t not in self.v["Token"]:
                continue
            df = self.v["Token"][t]["df"]
            for did, h in self.nb("Token", t, {"HAS_TOKEN"}, "Document"):
                d = docs[did]
                if doc_kind and d["doc_kind"] != doc_kind:
                    continue
                if synthetic_only and not d["synthetic"]:
                    continue
                score[did] += math.log(1 + (n - df + 0.5) / (df + 0.5)) * (h["tf"] * 2.2) / (
                    h["tf"] + 1.2 * (0.25 + 0.75 * d["n_tokens"] / avg))
                matched[did].add(t)
        top = sorted(score, key=lambda x: -score[x])[:k]
        return [{"D": [vtx("Document", d, {"doc_id": d, "title": docs[d]["title"], "doc_kind": docs[d]["doc_kind"],
                                           "score": score[d], "matched": sorted(matched[d])}) for d in top]}]

    def q_get_documents(self, ids):
        return [{"D": [vtx("Document", i, {"doc_id": i, "title": self.v["Document"][i]["title"],
                                           "doc_kind": self.v["Document"][i]["doc_kind"],
                                           "text": self.v["Document"][i]["text"]})
                       for i in ids if i in self.v["Document"]]}]

    def q_film_search(self, director_pattern="", title_pattern=""):
        out = {}
        for k, f in self.v["Film"].items():
            if (not director_pattern or like(f["director_key"], director_pattern)) and \
               (not title_pattern or like(f["title_key"], title_pattern)):
                out[k] = f
        if director_pattern:
            for pid in self.v["Person"]:
                if like(pid, director_pattern):
                    for fid, _ in self.nb("Person", pid, {"DIRECTOR_OF"}, "Film"):
                        if not title_pattern or like(self.v["Film"][fid]["title_key"], title_pattern):
                            out[fid] = self.v["Film"][fid]
        return [{"R": [vtx("Film", k, {"doc_id": k, **f}) for k, f in out.items()]}]

    def q_office_search(self, holder_pattern="", office_pattern=""):
        terms = {k: t for k, t in self.v["OfficeTerm"].items()
                 if (not holder_pattern or like(t["holder_key"], holder_pattern))
                 and (not office_pattern or like(t["office_key"], office_pattern))}
        nbp = set()
        for k in terms:
            for pid, _ in self.nb("OfficeTerm", k, {"PRECEDED_BY", "SUCCEEDED_BY"}, "Person"):
                nbp.add(pid)
        linked = {}
        for pid in nbp:
            for tid, _ in self.nb("Person", pid, {"HELD"}, "OfficeTerm"):
                t = self.v["OfficeTerm"][tid]
                if not office_pattern or like(t["office_key"], office_pattern):
                    linked[tid] = t
        return [{"terms": [vtx("OfficeTerm", k, {"term_id": k, **t}) for k, t in terms.items()]},
                {"neighbour_terms": [vtx("OfficeTerm", k, {"term_id": k, **t}) for k, t in linked.items()]}]

"""Score answers_public.jsonl against questions_public.jsonl.

Method (reported in metrics.json as accuracy_method):
  * not_in_corpus questions: 1 if our status is not_in_corpus, else 0.
  * other questions: 0 if we said not_in_corpus. Otherwise the gold answer is
    flattened into atomic facts (every string and number value; prose answers
    contribute their numbers and capitalised names). A fact counts as found if
    its normalised form appears in our answer (numbers as whole tokens).
    Score = facts found / facts, times 0.8 if answered/partial status differs.
  * accuracy_pct = mean score x 100. `exact` counts questions scoring 1.0.
This is recall-oriented: it does not penalise extra list items, which the
official scorer does, so treat it as an upper bound on list questions.
"""
import argparse
import json
import re
import sys

from r2.text import fold

METHOD = ("Fact-level recall against the published answers: gold answers flattened into atomic facts "
          "(string/number values; for prose answers, their numbers and capitalised names), each matched "
          "against the normalised answer text; not_in_corpus scored on status alone; x0.8 when "
          "answered/partial status differs. Does not penalise extra list items. See r2/score.py.")


def norm(s):
    s = fold(str(s))
    s = s.replace("×", "x")
    s = re.sub(r"[^a-z0-9.+]+", " ", s)
    # keep decimal points ('9.784') but not sentence full stops ('Velodrome.')
    return " " + " ".join(t.strip(".") for t in s.split() if t.strip(".")) + " "


def facts(gold):
    out = []
    if gold is None:
        return out
    if isinstance(gold, bool):
        return out
    if isinstance(gold, (int, float)):
        out.append(gold)
    elif isinstance(gold, str):
        words = gold.split()
        if len(words) <= 6:
            out.append(gold)
        else:   # prose: numbers and capitalised names
            out += re.findall(r"\d+(?:[.:]\d+)*", gold)
            out += [m.strip() for m in re.findall(r"(?:(?<=[^.]\s)|^)([A-Z][\w\-'’]+(?:\s+[A-Z][\w\-'’.]+)*)", gold)
                    if m.strip() not in ("No", "The", "It", "He", "She", "Yes", "Both", "Only", "A")]
    elif isinstance(gold, list):
        for g in gold:
            out += facts(g)
    elif isinstance(gold, dict):
        for k, v in gold.items():
            out += facts(v)
    return out


def found(fact, text):
    if isinstance(fact, (int, float)):
        f = fact
        cands = {str(f)}
        if isinstance(f, float) and f.is_integer():
            cands.add(str(int(f)))
        return any(re.search(rf"(?<![\d.]){re.escape(c)}(?![\d])", text) for c in cands)
    n = norm(fact)
    if n.strip() == "":
        return True
    if n in text:
        return True
    toks = n.split()
    return len(toks) > 1 and all(f" {t} " in text for t in toks)


def score_one(gold_q, ans):
    gs = gold_q.get("status")
    st = (ans or {}).get("status")
    if gs == "not_in_corpus":
        return (1.0 if st == "not_in_corpus" else 0.0), [], []
    if st == "not_in_corpus" or ans is None:
        return 0.0, [], facts(gold_q.get("answer"))
    fs = facts(gold_q.get("answer"))
    text = norm(json.dumps(ans.get("answer"), ensure_ascii=False))
    hit = [f for f in fs if found(f, text)]
    miss = [f for f in fs if not found(f, text)]
    s = len(hit) / len(fs) if fs else 1.0
    if st != gs:
        s *= 0.8
    return s, hit, miss


def score_file(gold_path, ans_path):
    gold = {json.loads(l)["qid"]: json.loads(l) for l in open(gold_path, encoding="utf-8") if l.strip()}
    ans = {json.loads(l)["qid"]: json.loads(l) for l in open(ans_path, encoding="utf-8") if l.strip()}
    rows = []
    cp, cr = [], []
    for qid, g in gold.items():
        s, hit, miss = score_one(g, ans.get(qid))
        row = {"qid": qid, "score": round(s, 3), "gold_status": g.get("status"),
               "status": (ans.get(qid) or {}).get("status"), "missing": [str(m) for m in miss][:8]}
        gd, ours = set(g.get("gold_doc_ids") or []), set((ans.get(qid) or {}).get("citations") or [])
        if gd:   # citation precision / recall against the published supporting documents
            row["cite_p"] = round(len(gd & ours) / len(ours), 3) if ours else 0.0
            row["cite_r"] = round(len(gd & ours) / len(gd), 3)
            cp.append(row["cite_p"])
            cr.append(row["cite_r"])
        rows.append(row)
    acc = sum(r["score"] for r in rows) / max(1, len(rows))
    out = {"accuracy_pct": round(100 * acc, 1), "exact": sum(1 for r in rows if r["score"] >= 0.999),
           "questions": len(rows), "per_question": rows}
    if cp:
        out["citation_precision_pct"] = round(100 * sum(cp) / len(cp), 1)
        out["citation_recall_pct"] = round(100 * sum(cr) / len(cr), 1)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("gold")
    ap.add_argument("answers")
    ap.add_argument("-v", action="store_true")
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    r = score_file(a.gold, a.answers)
    for row in r["per_question"]:
        if a.v or row["score"] < 0.999:
            print(f"{row['qid']}  {row['score']:.2f}  gold={row['gold_status']:<13} ours={row['status']}  "
                  f"missing={row['missing']}")
    print(f"accuracy {r['accuracy_pct']}%  exact {r['exact']}/{r['questions']}  "
          f"citations P {r.get('citation_precision_pct')}% R {r.get('citation_recall_pct')}%")


if __name__ == "__main__":
    main()

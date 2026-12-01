"""Compare answer files on the questions they share (development tool).
    python scripts/compare.py questions_public.jsonl a.jsonl b.jsonl ...
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.stdout.reconfigure(encoding="utf-8")
from r2.score import score_one  # noqa: E402

gold_path, files = sys.argv[1], sys.argv[2:]
gold = {json.loads(l)["qid"]: json.loads(l) for l in open(gold_path, encoding="utf-8") if l.strip()}
runs = {f: {json.loads(l)["qid"]: json.loads(l) for l in open(f, encoding="utf-8") if l.strip()} for f in files}
common = sorted(set.intersection(*(set(r) for r in runs.values())))
print(f"{len(common)} common questions\n")
print(f"{'run':38} {'acc%':>6} {'exact':>6} {'citeP':>6} {'citeR':>6} {'tok/q':>7} {'p50 s':>6} {'max s':>6} {'$ /q':>8}")
per_q = {}
for f, r in runs.items():
    meta = {}
    if os.path.exists(f + ".meta.json"):
        meta = json.load(open(f + ".meta.json"))
    pin, pout = meta.get("price_input_per_m", 0), meta.get("price_output_per_m", 0)
    sc, cp, cr, tok, lat, cost = [], [], [], [], [], []
    for q in common:
        a, g = r[q], gold[q]
        s, _, miss = score_one(g, a)
        sc.append(s)
        per_q.setdefault(q, []).append((round(s, 2), miss[:3]))
        gd, ours = set(g.get("gold_doc_ids") or []), set(a.get("citations") or [])
        if gd:
            cp.append(len(gd & ours) / len(ours) if ours else 0)
            cr.append(len(gd & ours) / len(gd))
        tok.append(a["input_tokens"] + a["output_tokens"])
        lat.append((a["latency_ms"] - (a.get("rate_limit_wait_ms") or 0)) / 1000)
        cost.append((a["input_tokens"] * pin + a["output_tokens"] * pout) / 1e6)
    n = len(common)
    lat_s = sorted(lat)
    print(f"{os.path.basename(f):38} {100 * sum(sc) / n:6.1f} {sum(1 for x in sc if x >= .999):6d} "
          f"{100 * sum(cp) / max(1, len(cp)):6.1f} {100 * sum(cr) / max(1, len(cr)):6.1f} {sum(tok) / n:7.0f} "
          f"{lat_s[n // 2]:6.1f} {lat_s[-1]:6.1f} {sum(cost) / n:8.5f}")
print()
for q in common:
    row = per_q[q]
    if any(s < .999 for s, _ in row):
        print(q, " | ".join(f"{s} {m}" for s, m in row))

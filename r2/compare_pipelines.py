"""Accuracy, citations, tokens, latency and cost for the three pipelines on the public
questions, computed only from their answer files (same scorer for all three).

    python -m r2.compare_pipelines            # writes outputs/pipelines/comparison.json
"""
import json
import os
import sys

from r2 import settings
from r2.metrics import pct          # the same percentile definition as metrics.json
from r2.score import METHOD, score_file

PIPELINES = [
    ("RAG", "outputs/pipelines/answers_public_rag.jsonl",
     "ChromaDB vector search (gemini-embedding-001, top 16 chunks, same 26k-char context budget as GraphRAG) -> one LLM call"),
    ("GraphRAG", "outputs/pipelines/answers_public_graphrag.jsonl",
     "fixed, non-agentic: deterministic entity linking -> linked subgraph from installed GSQL queries + "
     "in-graph BM25 + event_dossier expansion -> one LLM call"),
    ("Agentic GraphRAG", "answers_public.jsonl",
     "LLM plans its own TigerGraph tool calls in rounds, zero-token verification (submitted run)"),
]


def summarise(name, path, how, gold):
    rows = [json.loads(l) for l in open(os.path.join(settings.ROOT, path), encoding="utf-8") if l.strip()]
    meta_path = os.path.join(settings.ROOT, path + ".meta.json")
    meta = json.load(open(meta_path)) if os.path.exists(meta_path) else {}
    pin = meta.get("price_input_per_m", settings.PRICE_INPUT_PER_M)
    pout = meta.get("price_output_per_m", settings.PRICE_OUTPUT_PER_M)
    s = score_file(gold, os.path.join(settings.ROOT, path))
    n = len(rows)
    tin = sum(r["input_tokens"] for r in rows)
    tout = sum(r["output_tokens"] for r in rows)
    lat = [r["latency_ms"] - (r.get("rate_limit_wait_ms") or 0) for r in rows]
    llm = [sum(1 for t in r["trace"] if t.get("tool") in ("plan", "reason", "llm_answer")) for r in rows]
    tgq = [sum(1 for t in r["trace"] if t.get("tigergraph")) for r in rows]
    status = {k: sum(1 for r in rows if r["status"] == k) for k in ("answered", "partial", "not_in_corpus")}
    gold_rows = {json.loads(l)["qid"]: json.loads(l) for l in open(gold, encoding="utf-8") if l.strip()}
    nic = [q for q, g in gold_rows.items() if g.get("status") == "not_in_corpus"]
    by_q = {r["qid"]: r for r in rows}
    return {
        "pipeline": name, "how": how, "answers_file": path, "questions": n,
        "llm_model": meta.get("llm_model", settings.LLM_MODEL),
        "accuracy_pct": s["accuracy_pct"], "exact": s["exact"],
        "citation_precision_pct": s.get("citation_precision_pct"),
        "citation_recall_pct": s.get("citation_recall_pct"),
        "not_in_corpus_correct": f"{sum(1 for q in nic if (by_q.get(q) or {}).get('status') == 'not_in_corpus')}/{len(nic)}",
        "status_mix": status,
        "input_tokens_total": tin, "output_tokens_total": tout,
        "tokens_per_question_avg": round((tin + tout) / n, 1),
        "latency_ms_avg": round(sum(lat) / n, 1), "latency_ms_p50": pct(lat, 50), "latency_ms_p95": pct(lat, 95),
        "llm_calls_per_question_avg": round(sum(llm) / n, 2),
        "tigergraph_queries_per_question_avg": round(sum(tgq) / n, 2),
        "cost_usd_total": round((tin * pin + tout * pout) / 1e6, 4),
        "per_question_score": {r["qid"]: r["score"] for r in s["per_question"]},
    }


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    gold = os.path.join(settings.ROOT, "questions_public.jsonl")
    out = {"questions_file": "questions_public.jsonl", "accuracy_method": METHOD,
           "latency_note": "latency excludes client-side rate-limit waits (none in these runs)",
           "pipelines": [summarise(n, p, h, gold) for n, p, h in PIPELINES]}
    vi = os.path.join(settings.ROOT, "outputs", "vector_index.json")
    if os.path.exists(vi):
        out["vector_index"] = json.load(open(vi))
    path = os.path.join(settings.ROOT, "outputs", "pipelines", "comparison.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"{'pipeline':18} {'acc%':>6} {'exact':>6} {'citeP':>6} {'citeR':>6} {'NIC':>5} {'tok/q':>7} "
          f"{'p50 ms':>7} {'p95 ms':>7} {'LLM':>5} {'TG':>5} {'cost $':>7}")
    for p in out["pipelines"]:
        print(f"{p['pipeline']:18} {p['accuracy_pct']:6.1f} {p['exact']:6d} {p['citation_precision_pct']:6.1f} "
              f"{p['citation_recall_pct']:6.1f} {p['not_in_corpus_correct']:>5} {p['tokens_per_question_avg']:7.0f} "
              f"{p['latency_ms_p50']:7d} {p['latency_ms_p95']:7d} {p['llm_calls_per_question_avg']:5.2f} "
              f"{p['tigergraph_queries_per_question_avg']:5.2f} {p['cost_usd_total']:7.4f}")
    print(f"-> {path}")


if __name__ == "__main__":
    main()

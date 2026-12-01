"""metrics.json, computed ONLY from the answer files (so anyone can recompute it).

    python -m r2.metrics --public answers_public.jsonl --hidden answers_hidden.jsonl \
                         --gold questions_public.jsonl --out metrics.json
"""
import argparse
import json
import math
import os

from r2 import settings

LLM_TOOLS = {"plan", "reason", "llm_answer"}


def load(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def pct(vals, p):
    if not vals:
        return 0
    v = sorted(vals)
    k = (len(v) - 1) * p / 100
    lo, hi = math.floor(k), math.ceil(k)
    return int(round(v[lo] + (v[hi] - v[lo]) * (k - lo)))


def summarise(rows, accuracy=None, method=None, price_in=None, price_out=None):
    price_in = settings.PRICE_INPUT_PER_M if price_in is None else price_in
    price_out = settings.PRICE_OUTPUT_PER_M if price_out is None else price_out
    n = len(rows)
    for r in rows:   # older answer lines carry the wait only inside the trace
        if r.get("rate_limit_wait_ms") is None:
            r["rate_limit_wait_ms"] = sum(s.get("rate_limit_wait_ms") or 0 for s in r.get("trace", []))
    lat = [r["latency_ms"] for r in rows]
    # the same latencies without client-side waits for the LLM provider's rate limit
    lat_x = [r["latency_ms"] - (r.get("rate_limit_wait_ms") or 0) for r in rows]
    tin = sum(r["input_tokens"] for r in rows)
    tout = sum(r["output_tokens"] for r in rows)
    llm_calls = [sum(1 for s in r["trace"] if s.get("tool") in LLM_TOOLS) for r in rows]
    tg_q = [sum(1 for s in r["trace"] if s.get("tigergraph")) for r in rows]
    steps = [len(r["trace"]) for r in rows]
    out = {
        "questions": n,
        "accuracy_pct": accuracy,
    }
    if method:
        out["accuracy_method"] = method
    out.update({
        "answered": sum(1 for r in rows if r["status"] == "answered"),
        "partial_answers": sum(1 for r in rows if r["status"] == "partial"),
        "not_in_corpus_answers": sum(1 for r in rows if r["status"] == "not_in_corpus"),
        "input_tokens_total": tin,
        "output_tokens_total": tout,
        "tokens_per_question_avg": round((tin + tout) / n, 1) if n else 0,
        "latency_ms_avg": round(sum(lat) / n, 1) if n else 0,
        "latency_ms_p50": pct(lat, 50),
        "latency_ms_p95": pct(lat, 95),
        "latency_ms_p50_excl_rate_limit_wait": pct(lat_x, 50),
        "rate_limit_wait_ms_total": sum(r.get("rate_limit_wait_ms") or 0 for r in rows),
        "llm_calls_per_question_avg": round(sum(llm_calls) / n, 2) if n else 0,
        "tigergraph_queries_per_question_avg": round(sum(tg_q) / n, 2) if n else 0,
        "trace_steps_per_question_avg": round(sum(steps) / n, 2) if n else 0,
        "answers_with_tigergraph_step": sum(1 for x in tg_q if x > 0),
        "total_run_time_s": round(sum(lat) / 1000, 1),
        "cost_usd_total": round(tin / 1e6 * price_in + tout / 1e6 * price_out, 4),
        "cost_usd_per_question_avg": round((tin / 1e6 * price_in + tout / 1e6 * price_out) / n, 5) if n else 0,
    })
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--public", required=True)
    ap.add_argument("--hidden")
    ap.add_argument("--gold", help="questions_public.jsonl (with answers) for public accuracy")
    ap.add_argument("--out", default="metrics.json")
    a = ap.parse_args()
    from r2.score import METHOD, score_file
    pub = load(a.public)
    acc = score_file(a.gold, a.public)["accuracy_pct"] if a.gold else None
    meta_pub = _meta(a.public)
    res = {"public": summarise(pub, acc, METHOD if a.gold else None)}
    if a.hidden and os.path.exists(a.hidden):
        res["hidden"] = summarise(load(a.hidden), None)
    res["run_settings"] = {
        "llm_provider": meta_pub.get("llm_provider", settings.LLM_PROVIDER),
        "llm_model": meta_pub.get("llm_model", settings.LLM_MODEL),
        "temperature": meta_pub.get("temperature", settings.LLM_TEMPERATURE),
        "price_usd_per_1m_tokens": {"input": settings.PRICE_INPUT_PER_M, "output": settings.PRICE_OUTPUT_PER_M},
        "tigergraph_graph": meta_pub.get("tg_graph", settings.TG_GRAPH),
        "notes": "total_run_time_s is the sum of per-question latency_ms (run.sh answers several questions "
                 "in parallel, RUN_WORKERS, so the wall clock is shorter; see *.meta.json); cost is tokens x the "
                 "prices above, with thinking tokens counted as output. Every number is recomputable from the "
                 "answer files."}
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print(json.dumps(res, indent=2))


def _meta(path):
    try:
        with open(path + ".meta.json", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


if __name__ == "__main__":
    main()

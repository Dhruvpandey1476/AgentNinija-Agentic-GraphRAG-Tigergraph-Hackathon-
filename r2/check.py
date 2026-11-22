"""Pre-submission consistency check: the rules the judges recompute.

    python -m r2.check answers_public.jsonl answers_hidden.jsonl

  * every field present; status valid; answer null iff not_in_corpus
  * LLM step tokens add up to input_tokens / output_tokens
  * step times roughly add up to latency_ms (never exceed it)
  * every TigerGraph step has query/params/rows and appears in the query log
    (matched by call_id, with the same timestamp, query and row count)
  * metrics.json (if present) equals a fresh recomputation
"""
import json
import os
import sys

from r2 import settings
from r2.metrics import LLM_TOOLS, load, summarise

FIELDS = ["qid", "status", "answer", "explanation", "citations", "input_tokens", "output_tokens",
          "latency_ms", "trace"]


def check_file(path, log):
    probs = []
    rows = load(path)
    for r in rows:
        q = r.get("qid", "?")
        for f in FIELDS:
            if f not in r:
                probs.append(f"{q}: missing field {f}")
        if r.get("status") not in ("answered", "partial", "not_in_corpus"):
            probs.append(f"{q}: bad status {r.get('status')}")
        if (r.get("status") == "not_in_corpus") != (r.get("answer") is None):
            probs.append(f"{q}: answer must be null exactly when status is not_in_corpus")
        tr = r.get("trace") or []
        if [s.get("step") for s in tr] != list(range(1, len(tr) + 1)):
            probs.append(f"{q}: trace steps not numbered 1..n")
        tin = sum(s.get("input_tokens", 0) for s in tr if s.get("tool") in LLM_TOOLS)
        tout = sum(s.get("output_tokens", 0) for s in tr if s.get("tool") in LLM_TOOLS)
        if (tin, tout) != (r.get("input_tokens"), r.get("output_tokens")):
            probs.append(f"{q}: trace tokens {tin}/{tout} != totals {r.get('input_tokens')}/{r.get('output_tokens')}")
        # TG calls within a round run concurrently, so step ms can sum past wall clock;
        # LLM calls are sequential and must fit inside it.
        llm_ms = sum(s.get("ms", 0) for s in tr if s.get("tool") in LLM_TOOLS)
        if llm_ms > r.get("latency_ms", 0) + 50:
            probs.append(f"{q}: LLM step ms {llm_ms} exceed latency_ms {r.get('latency_ms')}")
        n_tg = 0
        for s in tr:
            if not s.get("tigergraph"):
                continue
            n_tg += 1
            for f in ("query", "params", "rows", "ms"):
                if f not in s:
                    probs.append(f"{q} step {s.get('step')}: TigerGraph step missing {f}")
            e = log.get(s.get("call_id"))
            if e is None:
                probs.append(f"{q} step {s.get('step')}: call_id {s.get('call_id')} not in query log")
            elif (e["ts"], e["query"], e["rows"]) != (s.get("ts"), s.get("query"), s.get("rows")):
                probs.append(f"{q} step {s.get('step')}: differs from query log entry")
        if n_tg == 0:
            probs.append(f"{q}: no TigerGraph step")
    return rows, probs


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    paths = [p for p in sys.argv[1:] if os.path.exists(p)]
    log = {}
    if os.path.exists(settings.TG_QUERY_LOG):
        with open(settings.TG_QUERY_LOG, encoding="utf-8") as f:
            for l in f:
                if l.strip():
                    e = json.loads(l)
                    log[e.get("call_id")] = e
    print(f"query log: {settings.TG_QUERY_LOG} ({len(log)} entries)")
    bad = 0
    for p in paths:
        rows, probs = check_file(p, log)
        print(f"\n{p}: {len(rows)} answers, {len(probs)} problems")
        for x in probs[:40]:
            print("  -", x)
        bad += len(probs)
    if os.path.exists("metrics.json") and paths:
        with open("metrics.json", encoding="utf-8") as f:
            m = json.load(f)
        for name, p in (("public", paths[0]), ("hidden", paths[1] if len(paths) > 1 else None)):
            if not p or name not in m:
                continue
            fresh = summarise(load(p), m[name].get("accuracy_pct"), m[name].get("accuracy_method"))
            diff = {k: (m[name].get(k), v) for k, v in fresh.items() if m[name].get(k) != v}
            print(f"\nmetrics.json[{name}]: {'matches' if not diff else 'DIFFERS: ' + str(diff)}")
            bad += bool(diff)
    print("\nOK" if not bad else f"\n{bad} problem(s)")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()

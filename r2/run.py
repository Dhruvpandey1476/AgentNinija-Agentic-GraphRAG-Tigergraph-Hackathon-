"""Answer a question file.

    python -m r2.run questions_public.jsonl answers_public.jsonl
    python -m r2.run questions_hidden.jsonl answers_hidden.jsonl
    python -m r2.run --ask "Who won the men's 100 metres at the 2028 Summer Olympics?"

Answers are appended as each question finishes, so an interrupted run
resumes where it stopped (--fresh starts over). Run settings are recorded in
<answers>.meta.json.
"""
import argparse
import json
import os
import sys
import threading
import time
import uuid

from r2 import settings
from r2.llm import QuotaExhausted


def load_questions(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def build_agent():
    from r2.agent import Agent
    from r2.tg import TG
    return Agent(TG())


def tigergraph_ok(tg):
    """Pre-flight: one cheap installed query before any LLM tokens are spent."""
    try:
        tg.run("games_neighbors", {"yr": 2024, "season": "Summer"}, log=False)
        return True
    except Exception as e:
        print(f"[stop] TigerGraph is not answering ({str(e)[:200]}).\n"
              f"       Start the workspace (tgcloud.io -> Workspaces -> Resume) and try again.", flush=True)
        return False


def to_record(q, out):
    return {"qid": q.get("qid", ""), "question": q["question"], "status": out["status"],
            "answer": out["answer"], "explanation": out["explanation"], "citations": out["citations"],
            "input_tokens": out["input_tokens"], "output_tokens": out["output_tokens"],
            "latency_ms": out["latency_ms"], "rate_limit_wait_ms": out.get("rate_limit_wait_ms", 0),
            "trace": out["trace"]}


def print_pretty(rec):
    """Human-readable trace for live demos."""
    print(f"\nQ: {rec['question']}\n")
    for s in rec["trace"]:
        if s.get("tigergraph"):
            print(f"  {s['step']:>2}. [TigerGraph] {s['tool']} -> {s['query']}"
                  f"({json.dumps(s['params'], ensure_ascii=False)[:110]})  rows={s['rows']}  {s['ms']} ms")
        elif s["tool"] in ("plan", "reason", "llm_answer"):
            extra = f"  plan: {s['plan']}" if s.get("plan") else ""
            print(f"  {s['step']:>2}. [LLM] {s['tool']}  in={s.get('input_tokens')} out={s.get('output_tokens')} "
                  f"{s['ms']} ms{extra}")
        else:
            print(f"  {s['step']:>2}. [check] {s['tool']} {json.dumps({k: v for k, v in s.items() if k not in ('step', 'tool', 'tigergraph', 'ms')}, ensure_ascii=False)[:120]}")
    print(f"\nstatus: {rec['status']}")
    print("answer:", json.dumps(rec["answer"], indent=2, ensure_ascii=False))
    print(f"explanation: {rec['explanation']}")
    print(f"citations: {rec['citations']}")
    print(f"tokens: {rec['input_tokens']} in / {rec['output_tokens']} out   latency: {rec['latency_ms']} ms\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("questions", nargs="?")
    ap.add_argument("answers", nargs="?")
    ap.add_argument("--ask", help="answer one question and print it")
    ap.add_argument("--json", action="store_true", help="with --ask: print the raw record")
    ap.add_argument("--fresh", action="store_true", help="ignore existing answers and start over")
    ap.add_argument("--only", help="comma-separated qids to (re)run")
    ap.add_argument("--workers", type=int, default=int(os.environ.get("RUN_WORKERS", "4")),
                    help="questions answered in parallel (each worker has its own TigerGraph client)")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    agent = build_agent()
    if not tigergraph_ok(agent.tg):
        sys.exit(4)
    if args.ask:
        out = agent.answer(args.ask, qid="adhoc", run_id="adhoc-" + uuid.uuid4().hex[:8])
        rec = to_record({"question": args.ask, "qid": "adhoc"}, out)
        if args.json:
            print(json.dumps(rec, indent=2, ensure_ascii=False))
        else:
            print_pretty(rec)
        return
    if not (args.questions and args.answers):
        ap.error("give QUESTIONS ANSWERS, or --ask")

    qs = load_questions(args.questions)
    only = set(args.only.split(",")) if args.only else None
    done = {}
    if os.path.exists(args.answers) and not args.fresh:
        with open(args.answers, encoding="utf-8") as f:
            for l in f:
                if l.strip():
                    r = json.loads(l)
                    done[r["qid"]] = r
    run_id = time.strftime("%Y%m%dT%H%M%S") + "-" + uuid.uuid4().hex[:6]
    meta_path = args.answers + ".meta.json"
    meta = {"run_id": run_id, "questions_file": os.path.basename(args.questions),
            "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "llm_provider": settings.LLM_PROVIDER, "llm_model": settings.LLM_MODEL,
            "temperature": settings.LLM_TEMPERATURE, "seed": settings.LLM_SEED,
            "reasoning_effort": settings.LLM_REASONING_EFFORT, "max_agent_rounds": settings.MAX_AGENT_ROUNDS,
            "tg_graph": settings.TG_GRAPH,
            "price_input_per_m": settings.PRICE_INPUT_PER_M, "price_output_per_m": settings.PRICE_OUTPUT_PER_M}
    t0 = time.time()
    todo = [(i, q) for i, q in enumerate(qs, 1)
            if (not only or q.get("qid", f"q{i}") in only) and (q.get("qid", f"q{i}") not in done or only)]
    workers = max(1, min(args.workers, len(todo) or 1))
    meta["workers"] = workers
    lock = threading.Lock()
    stop = {"msg": None}
    agents = [agent] + [build_agent() for _ in range(workers - 1)]   # one TigerGraph client each

    def save():
        # rewrite in question order so the file is always complete and ordered
        with open(args.answers + ".tmp", "w", encoding="utf-8") as f:
            for qq in qs:
                k = qq.get("qid")
                if k in done:
                    f.write(json.dumps(done[k], ensure_ascii=False) + "\n")
        os.replace(args.answers + ".tmp", args.answers)

    def work(slot):
        ag = agents[slot]
        while True:
            with lock:
                if stop["msg"] or not todo:
                    return
                i, q = todo.pop(0)
            qid = q.get("qid", f"q{i}")
            out = None
            for attempt in range(3):
                try:
                    out = ag.answer(q["question"], qid=qid, run_id=run_id)
                except QuotaExhausted as e:
                    with lock:
                        stop["msg"] = (f"every LLM key is out of its daily quota ({str(e)[:120]}). Add a key to "
                                       f"LLM_FALLBACK_KEYS in .env and re-run the same command to resume.")
                    return
                # an LLM call that failed after its own retries (timeout, outage) is an
                # infrastructure failure, not an answer: ask the question again
                if not any(s.get("tool") == "llm_error" for s in out["trace"]):
                    break
                with lock:
                    print(f"[retry] {qid}: LLM call failed ({out['explanation'][:90]}); attempt {attempt + 2}/3",
                          flush=True)
            if any(s.get("tool") == "llm_error" for s in out["trace"]):
                with lock:
                    stop["msg"] = (f"the LLM API kept failing for {qid}; that answer was NOT saved. "
                                   "Re-run the same command to resume.")
                return
            tg_steps = [s for s in out["trace"] if s.get("tigergraph")]
            if tg_steps and not any(s.get("ok") for s in tg_steps):
                with lock:
                    stop["msg"] = (f"every TigerGraph call for {qid} failed (workspace stopped or unreachable?). "
                                   "That answer was NOT saved. Start the workspace and re-run the same command.")
                return
            rec = to_record(q, out)
            with lock:
                done[qid] = rec
                print(f"[{i}/{len(qs)}] {qid} {rec['status']:<13} {rec['latency_ms']:>6} ms "
                      f"{rec['input_tokens'] + rec['output_tokens']:>6} tok  "
                      f"{json.dumps(rec['answer'], ensure_ascii=False)[:110]}", flush=True)
                save()

    threads = [threading.Thread(target=work, args=(k,)) for k in range(workers)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    if stop["msg"]:
        print(f"\n[stop] {stop['msg']}\n       {len(done)} answers are saved.", flush=True)
        sys.exit(3)
    meta["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    meta["wall_clock_s"] = round(time.time() - t0, 1)
    meta["answered_in_file"] = len(done)
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(f"[run] {len(done)}/{len(qs)} answers in {args.answers}  ({meta['wall_clock_s']} s)")


if __name__ == "__main__":
    main()

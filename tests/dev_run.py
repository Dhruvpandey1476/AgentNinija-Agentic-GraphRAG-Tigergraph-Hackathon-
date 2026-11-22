"""DEV ONLY: run the real agent + real LLM over the test-double graph, to
iterate on prompts before TigerGraph is available. Not used by run.sh.
    python tests/dev_run.py corpus.jsonl questions.jsonl out.jsonl qid1,qid2,..."""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.stdout.reconfigure(encoding="utf-8")
from tests.fake_tigergraph import FakeTG   # noqa: E402
from r2.agent import Agent                 # noqa: E402

corpus, qpath, out = sys.argv[1:4]
only = set(sys.argv[4].split(",")) if len(sys.argv) > 4 and sys.argv[4] else None
qs = [json.loads(l) for l in open(qpath, encoding="utf-8") if l.strip()]
agent = Agent(FakeTG(corpus))
with open(out, "a", encoding="utf-8") as f:
    for q in qs:
        if only and q["qid"] not in only:
            continue
        r = agent.answer(q["question"], qid=q["qid"], run_id="dev")
        rec = {"qid": q["qid"], "question": q["question"], **r}
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        f.flush()
        print(f"{q['qid']} {r['status']} {r['input_tokens']}+{r['output_tokens']} tok {r['latency_ms']}ms "
              f"llm={r['llm_calls']}\n  A: {json.dumps(r['answer'], ensure_ascii=False)[:400]}\n"
              f"  E: {r['explanation'][:300]}\n  C: {r['citations']}", flush=True)

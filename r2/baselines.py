"""Baseline pipelines for the 3-way comparison required by the brief.

  RAG       question -> ChromaDB vector search over corpus chunks -> one LLM call
  GraphRAG  question -> fixed TigerGraph retrieval (in-graph BM25 search, then a
            graph expansion from the events found to their linked source
            records) -> one LLM call
  (Agentic GraphRAG is r2/agent.py: the LLM plans its own tool calls in rounds.)

All three use the same LLM, settings and answer format, and write the same answer
records (status, answer, explanation, citations, tokens, latency, trace), so
r2/score.py and r2/metrics.py treat them identically.

    python -m r2.baselines index                      # build the ChromaDB index once
    python -m r2.baselines rag questions_public.jsonl outputs/pipelines/answers_public_rag.jsonl
    python -m r2.baselines graphrag questions_public.jsonl outputs/pipelines/answers_public_graphrag.jsonl
"""
import argparse
import json
import os
import re
import sys
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor

from r2 import settings
from r2.agent import Trace, _clip_json, _plain
from r2.llm import LLM, LLMError, parse_json
from r2.prompts import ANSWER_ONLY_SYSTEM

CHROMA_DIR = os.path.join(settings.ROOT, "outputs", "vector", "chroma")
COLLECTION = "corpus_chunks"
EMBED_MODEL = os.environ.get("EMBED_MODEL", "gemini-embedding-001")
EMBED_DIM = int(os.environ.get("EMBED_DIM", "768"))
CHUNK_CHARS = 1200
CHUNK_OVERLAP = 200
TOP_K = 8
CONTEXT_CHARS = 14000


# --------------------------------------------------------------------------- embeddings
def _embed_client():
    from openai import OpenAI
    key = os.environ.get("GEMINI_API_KEY", "")
    return OpenAI(base_url="https://generativelanguage.googleapis.com/v1beta/openai/", api_key=key,
                  timeout=120, max_retries=3)


def embed(texts, client=None):
    client = client or _embed_client()
    r = client.embeddings.create(model=EMBED_MODEL, input=texts, dimensions=EMBED_DIM)
    return [d.embedding for d in r.data]


def chunks_of(doc):
    """Title-prefixed, overlapping character windows along paragraph boundaries."""
    title, text = doc.get("title", ""), doc.get("text", "")
    paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    out, cur = [], ""
    for p in paras:
        while len(p) > CHUNK_CHARS:                      # very long paragraph: hard split
            if cur:
                out.append(cur)
                cur = ""
            out.append(p[:CHUNK_CHARS])
            p = p[CHUNK_CHARS - CHUNK_OVERLAP:]
        if len(cur) + len(p) + 1 > CHUNK_CHARS and cur:
            out.append(cur)
            cur = cur[-CHUNK_OVERLAP:] + "\n" + p
        else:
            cur = (cur + "\n" + p) if cur else p
    if cur:
        out.append(cur)
    return [f"{title}\n{c}" for c in out] or [title]


def build_index(corpus_path, batch=100, workers=6):
    import chromadb
    client = chromadb.PersistentClient(path=CHROMA_DIR)
    try:
        client.delete_collection(COLLECTION)
    except Exception:
        pass
    col = client.create_collection(COLLECTION, metadata={"hnsw:space": "cosine"})
    ids, docs, metas = [], [], []
    for line in open(corpus_path, encoding="utf-8"):
        if not line.strip():
            continue
        d = json.loads(line)
        for i, c in enumerate(chunks_of(d)):
            ids.append(f"{d['doc_id']}#{i}")
            docs.append(c)
            metas.append({"doc_id": d["doc_id"], "title": d.get("title", "")[:200]})
    print(f"[index] {len(ids)} chunks from {corpus_path}; embedding with {EMBED_MODEL} ({EMBED_DIM} dims)",
          flush=True)
    batches = [range(i, min(i + batch, len(ids))) for i in range(0, len(ids), batch)]
    ec = _embed_client()
    done = [0]
    lock = threading.Lock()

    def one(rng):
        vecs = embed([docs[j] for j in rng], ec)
        with lock:
            col.add(ids=[ids[j] for j in rng], documents=[docs[j] for j in rng],
                    metadatas=[metas[j] for j in rng], embeddings=vecs)
            done[0] += len(rng)
            if done[0] % 2000 < batch:
                print(f"[index] {done[0]}/{len(ids)}", flush=True)

    t0 = time.time()
    with ThreadPoolExecutor(max_workers=workers) as ex:
        list(ex.map(one, batches))
    info = {"chunks": col.count(), "docs": len({m["doc_id"] for m in metas}), "embed_model": EMBED_MODEL,
            "embed_dim": EMBED_DIM, "chunk_chars": CHUNK_CHARS, "chunk_overlap": CHUNK_OVERLAP,
            "vector_db": "ChromaDB " + chromadb.__version__, "seconds": round(time.time() - t0, 1)}
    with open(os.path.join(settings.ROOT, "outputs", "vector_index.json"), "w") as f:
        json.dump(info, f, indent=2)
    print(f"[index] done: {info}", flush=True)


# --------------------------------------------------------------------------- shared answer step
def _answer(llm, trace, question, context, doc_ids):
    messages = [{"role": "system", "content": ANSWER_ONLY_SYSTEM},
                {"role": "user", "content": f"Question: {question}\n\nContext (the ONLY evidence you may use):\n"
                                            f"{context}\n\nRespond with the final JSON object now."}]
    try:
        text, i, o, ms = llm.chat(messages)
    except LLMError as e:
        trace.add(tool="llm_error", tigergraph=False, ms=0, error=str(e)[:300])
        return None, 0, 0
    step = trace.add(tool="llm_answer", tigergraph=False, input_tokens=i, output_tokens=o, ms=ms)
    w = getattr(llm, "last_wait_ms", 0) or 0
    if w:
        step["rate_limit_wait_ms"] = w
    try:
        msg = parse_json(text)
    except ValueError:
        msg = None
    final = (msg or {}).get("final", msg) if isinstance(msg, dict) else None
    return final, i, o


def _finalise(final, doc_ids):
    if not isinstance(final, dict):
        return {"status": "not_in_corpus", "answer": None,
                "explanation": "The pipeline did not produce a parseable answer.", "citations": []}
    status = str(final.get("status", "")).strip().lower().replace(" ", "_")
    if status not in ("answered", "partial", "not_in_corpus"):
        status = "partial" if final.get("answer") not in (None, "", [], {}) else "not_in_corpus"
    answer = _plain(final.get("answer"))
    if isinstance(answer, bool):
        answer = ("Yes. " if answer else "No. ") + str(final.get("explanation", "")).strip()
    if answer in (None, "", [], {}):
        status = "not_in_corpus"
    if status == "not_in_corpus":
        answer = None
    cites = []
    for c in final.get("citations") or []:
        c = str(c).strip()
        if c in doc_ids and c not in cites:
            cites.append(c)
    return {"status": status, "answer": answer,
            "explanation": _plain(str(final.get("explanation", "")).strip()), "citations": cites}


# --------------------------------------------------------------------------- RAG
class RAG:
    name = "rag"

    def __init__(self):
        import chromadb
        self.col = chromadb.PersistentClient(path=CHROMA_DIR).get_collection(COLLECTION)
        self.ec = _embed_client()
        self.llm = LLM()

    def answer(self, question, qid="", run_id=""):
        t0 = time.perf_counter()
        trace = Trace()
        t1 = time.perf_counter()
        qv = embed([question], self.ec)[0]
        trace.add(tool="embed_query", tigergraph=False, model=EMBED_MODEL, ms=int((time.perf_counter() - t1) * 1000))
        t1 = time.perf_counter()
        res = self.col.query(query_embeddings=[qv], n_results=TOP_K)
        docs, metas, dists = res["documents"][0], res["metadatas"][0], res["distances"][0]
        trace.add(tool="vector_search", tigergraph=False, store="ChromaDB", top_k=TOP_K, rows=len(docs),
                  hits=[f"{m['doc_id']} ({1 - d:.3f})" for m, d in zip(metas, dists)],
                  ms=int((time.perf_counter() - t1) * 1000))
        parts, used = [], 0
        for doc, m in zip(docs, metas):
            block = f"[doc_id {m['doc_id']}] {doc}"
            if used + len(block) > CONTEXT_CHARS:
                break
            parts.append(block)
            used += len(block)
        ids = {m["doc_id"] for m in metas}
        final, i, o = _answer(self.llm, trace, question, "\n\n".join(parts), ids)
        out = _finalise(final, ids)
        return self._wrap(out, trace, t0, i, o)

    @staticmethod
    def _wrap(out, trace, t0, i, o):
        out["input_tokens"], out["output_tokens"] = i, o
        out["latency_ms"] = int((time.perf_counter() - t0) * 1000)
        out["rate_limit_wait_ms"] = sum(s.get("rate_limit_wait_ms", 0) for s in trace.steps)
        out["llm_calls"] = sum(1 for s in trace.steps if s.get("tool") == "llm_answer")
        out["trace"] = trace.steps
        return out


# --------------------------------------------------------------------------- GraphRAG
class GraphRAG:
    """Fixed, non-agentic retrieval from TigerGraph: the same installed queries the agent
    uses, but always the same two steps and one LLM call."""
    name = "graphrag"

    def __init__(self, tg=None):
        from r2.tg import TG
        self.tg = tg or TG()
        self.llm = LLM()

    def answer(self, question, qid="", run_id=""):
        from r2.tools import Tools
        t0 = time.perf_counter()
        trace = Trace()
        self.tg.context.update({"run_id": run_id, "qid": qid})

        def hook(tool, entry):
            trace.add(tool=tool, tigergraph=True, query=entry["query"], params=entry["params"], rows=entry["rows"],
                      ms=entry["ms"], ts=entry["ts"], call_id=entry["call_id"], ok=entry["ok"])

        tools = Tools(self.tg, hook)
        blocks = []
        # 1. in-graph BM25 retrieval: best documents + passages + their source records
        try:
            hits = tools.search_text(question, k=6)
        except Exception as e:
            hits = {"error": str(e)[:200]}
        blocks.append("[search_text]\n" + _clip_json(hits, 7000))
        # 2. graph expansion: for the top Olympic event documents found, the event and every
        #    source record linked to it directly or through its athletes (event_dossier)
        event_ids = [h["doc_id"] for h in (hits.get("hits") or [])
                     if h.get("kind") == "olympic_event"][:2] if isinstance(hits, dict) else []
        for d in event_ids:
            try:
                ev = tools.event_evidence(doc_id=d)
            except Exception as e:
                ev = {"error": str(e)[:200]}
            blocks.append(f"[event_evidence {d}]\n" + _clip_json(ev, 5000))
        final, i, o = _answer(self.llm, trace, question, "\n\n".join(blocks), tools.seen_docs)
        out = _finalise(final, tools.seen_docs)
        return RAG._wrap(out, trace, t0, i, o)


# --------------------------------------------------------------------------- runner
def run(kind, questions, answers, workers):
    from r2.run import load_questions, to_record
    qs = load_questions(questions)
    done = {}
    if os.path.exists(answers):
        for l in open(answers, encoding="utf-8"):
            if l.strip():
                r = json.loads(l)
                done[r["qid"]] = r
    todo = [q for q in qs if q["qid"] not in done]
    run_id = time.strftime("%Y%m%dT%H%M%S") + "-" + kind + "-" + uuid.uuid4().hex[:4]
    if kind == "rag":
        pipes = [RAG() for _ in range(workers)]
    else:
        from r2.run import tigergraph_ok
        pipes = [GraphRAG() for _ in range(workers)]
        if not tigergraph_ok(pipes[0].tg):
            sys.exit(4)
    stop = {"msg": None}
    lock = threading.Lock()
    t0 = time.time()

    def save():
        os.makedirs(os.path.dirname(answers) or ".", exist_ok=True)
        with open(answers + ".tmp", "w", encoding="utf-8") as f:
            for q in qs:
                if q["qid"] in done:
                    f.write(json.dumps(done[q["qid"]], ensure_ascii=False) + "\n")
        os.replace(answers + ".tmp", answers)

    def work(slot):
        p = pipes[slot]
        while True:
            with lock:
                if not todo or stop["msg"]:
                    return
                q = todo.pop(0)
            for attempt in range(3):
                out = p.answer(q["question"], qid=q["qid"], run_id=run_id)
                if not any(s.get("tool") == "llm_error" for s in out["trace"]):
                    break
            tg_steps = [s for s in out["trace"] if s.get("tigergraph")]
            if any(s.get("tool") == "llm_error" for s in out["trace"]) or (
                    tg_steps and not any(s.get("ok") for s in tg_steps)):
                with lock:
                    stop["msg"] = (f"{q['qid']}: the LLM or every TigerGraph call failed; that answer was NOT "
                                   "saved. Fix the cause (workspace suspended?) and re-run to resume.")
                return
            rec = to_record(q, out)
            rec["pipeline"] = kind
            with lock:
                done[q["qid"]] = rec
                print(f"[{kind}] {q['qid']} {rec['status']:<13} {rec['latency_ms']:>6} ms "
                      f"{rec['input_tokens'] + rec['output_tokens']:>6} tok", flush=True)
                save()

    threads = [threading.Thread(target=work, args=(k,)) for k in range(workers)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    if stop["msg"]:
        print(f"[stop] {stop['msg']}  ({len(done)} answers saved)", flush=True)
        sys.exit(3)
    meta = {"pipeline": kind, "run_id": run_id, "llm_provider": settings.LLM_PROVIDER, "llm_model": settings.LLM_MODEL,
            "temperature": settings.LLM_TEMPERATURE, "seed": settings.LLM_SEED,
            "reasoning_effort": settings.LLM_REASONING_EFFORT, "workers": workers,
            "price_input_per_m": settings.PRICE_INPUT_PER_M, "price_output_per_m": settings.PRICE_OUTPUT_PER_M,
            "wall_clock_s": round(time.time() - t0, 1)}
    if kind == "rag":
        meta.update({"vector_db": "ChromaDB", "embed_model": EMBED_MODEL, "embed_dim": EMBED_DIM, "top_k": TOP_K})
    with open(answers + ".meta.json", "w") as f:
        json.dump(meta, f, indent=2)
    print(f"[{kind}] {len(done)}/{len(qs)} answers in {answers}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=["index", "rag", "graphrag"])
    ap.add_argument("questions", nargs="?")
    ap.add_argument("answers", nargs="?")
    ap.add_argument("--workers", type=int, default=int(os.environ.get("RUN_WORKERS", "4")))
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    if a.kind == "index":
        build_index(a.questions or "corpus.jsonl")
    else:
        if not (a.questions and a.answers):
            ap.error("give QUESTIONS ANSWERS")
        run(a.kind, a.questions, a.answers, a.workers)


if __name__ == "__main__":
    main()

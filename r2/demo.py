"""Live-demo UI: type a question, watch the plan, every TigerGraph query, the
checks and the cited answer. Same agent and settings as run.sh.

    python -m r2.demo            # http://localhost:8028

Endpoints
  GET  /            the page (r2/static/demo.html)
  GET  /status      TigerGraph reachability, graph size, model
  POST /ask         {"question": ...} -> the same record run.sh writes
  GET  /doc/<id>    one corpus document from TigerGraph (citation viewer)
"""
import json
import os
import threading
import time
import uuid

from flask import Flask, jsonify, request, send_file

from r2 import settings
from r2.run import build_agent

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

app = Flask(__name__)
_agent = None
_lock = threading.Lock()


def agent():
    global _agent
    if _agent is None:
        _agent = build_agent()
    return _agent


def _ping():
    t0 = time.perf_counter()
    agent().tg.run("games_neighbors", {"yr": 2024, "season": "Summer"}, log=False)
    return int((time.perf_counter() - t0) * 1000)


@app.get("/status")
def status():
    counts = {}
    try:
        with open(os.path.join(ROOT, "outputs", "graph_counts.json"), encoding="utf-8") as f:
            counts = json.load(f)
    except Exception:
        pass
    v = counts.get("vertices", {})
    e = counts.get("edges", {})
    out = {"graph": settings.TG_GRAPH, "model": settings.LLM_MODEL, "provider": settings.LLM_PROVIDER,
           "vertices": sum(v.values()) if v else None, "edges": sum(e.values()) if e else None,
           "vertex_types": len(v), "edge_types": len(e),
           "price_in": settings.PRICE_INPUT_PER_M, "price_out": settings.PRICE_OUTPUT_PER_M}
    try:
        out["tigergraph"] = "online"
        out["ping_ms"] = _ping()
    except Exception as ex:
        out["tigergraph"] = "offline"
        out["error"] = str(ex)[:200]
    return jsonify(out)


@app.post("/ask")
def ask():
    q = (request.get_json(force=True) or {}).get("question", "").strip()
    if not q:
        return jsonify({"error": "empty question"}), 400
    with _lock:     # one question at a time, as in run.sh
        try:
            a = agent()
            _ping()
        except Exception as e:
            return jsonify({"error": "TigerGraph is not answering (workspace suspended?). Resume it at "
                                     f"tgcloud.io and ask again. [{str(e)[:160]}]"}), 503
        try:
            out = a.answer(q, qid="demo", run_id="demo-" + uuid.uuid4().hex[:8])
        except Exception as e:   # e.g. every LLM key out of daily quota
            return jsonify({"error": f"LLM call failed: {type(e).__name__}: {str(e)[:200]}"}), 503
    tg_steps = [s for s in out["trace"] if s.get("tigergraph")]
    if tg_steps and not any(s.get("ok") for s in tg_steps):
        return jsonify({"error": "Every TigerGraph call failed (workspace suspended?). Resume it and ask again."}), 503
    return jsonify({"question": q, **out})


@app.get("/doc/<doc_id>")
def doc(doc_id):
    """Read one document straight from TigerGraph (not part of any answer's trace)."""
    try:
        res, _ = agent().tg.run("get_documents", {"ids": [doc_id]}, log=False)
        rows = []
        for block in res or []:
            for d in block.get("D", []) if isinstance(block, dict) else []:
                a = d.get("attributes", d)
                rows.append({k.split(".", 1)[-1]: x for k, x in a.items()})
        if not rows:
            return jsonify({"error": "document not found"}), 404
        r = rows[0]
        return jsonify({"doc_id": r.get("doc_id", doc_id), "title": r.get("title", ""),
                        "kind": r.get("doc_kind", ""), "text": r.get("text", "")})
    except Exception as e:
        return jsonify({"error": str(e)[:200]}), 503


@app.get("/")
def index():
    return send_file(os.path.join(HERE, "static", "demo.html"))


if __name__ == "__main__":
    print("Agentic GraphRAG demo on http://localhost:8028")
    app.run(host="127.0.0.1", port=8028, debug=False)

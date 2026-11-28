"""Live-demo UI: type a question, watch the plan, every TigerGraph query, the
checks and the cited answer. Same agent and settings as run.sh.

    python -m r2.demo            # http://localhost:8028
"""
import json
import threading
import uuid

from flask import Flask, jsonify, request

from r2.run import build_agent

app = Flask(__name__)
_agent = None
_lock = threading.Lock()


def agent():
    global _agent
    if _agent is None:
        _agent = build_agent()
    return _agent


@app.post("/ask")
def ask():
    q = (request.get_json(force=True) or {}).get("question", "").strip()
    if not q:
        return jsonify({"error": "empty question"}), 400
    with _lock:     # one question at a time, as in run.sh
        try:
            a = agent()
            a.tg.run("games_neighbors", {"yr": 2024, "season": "Summer"}, log=False)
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


@app.get("/")
def index():
    return PAGE


PAGE = """<!doctype html><html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Agentic GraphRAG</title>
<style>
:root{--bg:#fbfaf8;--fg:#1d1d1b;--mut:#6b6860;--card:#fff;--line:#e4e1da;--acc:#e8590c;--tg:#0b7285;--llm:#5f3dc4}
@media (prefers-color-scheme:dark){:root{--bg:#161614;--fg:#ecebe8;--mut:#a09c93;--card:#201f1c;--line:#34322d;--acc:#ff8a3d;--tg:#3bc9db;--llm:#9775fa}}
body{margin:0;background:var(--bg);color:var(--fg);font:15px/1.5 system-ui,sans-serif}
main{max-width:980px;margin:0 auto;padding:24px 16px}
h1{font-size:20px;margin:0 0 4px}.sub{color:var(--mut);margin:0 0 18px}
form{display:flex;gap:8px}input{flex:1;padding:10px 12px;border:1px solid var(--line);border-radius:8px;background:var(--card);color:var(--fg);font:inherit}
button{padding:10px 16px;border:0;border-radius:8px;background:var(--acc);color:#fff;font:inherit;cursor:pointer}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:14px 16px;margin-top:16px}
.st{display:inline-block;padding:2px 8px;border-radius:99px;font-size:13px;border:1px solid var(--line)}
pre{white-space:pre-wrap;word-break:break-word;margin:6px 0 0;font:13px/1.45 ui-monospace,monospace}
.step{display:grid;grid-template-columns:28px 96px 1fr 80px;gap:8px;padding:6px 0;border-top:1px solid var(--line);font-size:13px}
.k-tg{color:var(--tg);font-weight:600}.k-llm{color:var(--llm);font-weight:600}.k-chk{color:var(--mut);font-weight:600}
.num{text-align:right;color:var(--mut);font-variant-numeric:tabular-nums}.mut{color:var(--mut)}
</style></head><body><main>
<h1>Agentic GraphRAG on TigerGraph</h1>
<p class="sub">Ask anything about the corpus. Every step below is a real LLM call or installed TigerGraph query.</p>
<form id="f"><input id="q" placeholder="e.g. Who was the officially confirmed bronze medallist in the LA 2028 men's 100 metres?" autofocus><button>Ask</button></form>
<div id="out"></div>
<script>
const esc=s=>String(s??'').replace(/[&<>]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;'}[c]));
document.getElementById('f').onsubmit=async e=>{e.preventDefault();
 const q=document.getElementById('q').value.trim(); if(!q) return;
 const out=document.getElementById('out'); out.innerHTML='<div class="card mut">Thinking…</div>';
 try{const r=await fetch('/ask',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({question:q})});
  const d=await r.json(); if(d.error){out.innerHTML='<div class="card">'+esc(d.error)+'</div>';return;}
  let steps=d.trace.map(s=>{let kind,txt;
   if(s.tigergraph){kind='<span class="k-tg">TigerGraph</span>';txt=esc(s.tool)+' → <b>'+esc(s.query)+'</b> '+esc(JSON.stringify(s.params))+' <span class="mut">rows='+s.rows+'</span>';}
   else if(['plan','reason','llm_answer'].includes(s.tool)){kind='<span class="k-llm">LLM</span>';txt=esc(s.tool)+' <span class="mut">in '+s.input_tokens+' / out '+s.output_tokens+' tok</span>'+(s.plan?'<br>'+esc(s.plan):'');}
   else{kind='<span class="k-chk">check</span>';txt=esc(s.tool)+' '+esc(JSON.stringify(s.ungrounded??s.error??''));}
   return '<div class="step"><span class="num">'+s.step+'</span>'+kind+'<span>'+txt+'</span><span class="num">'+s.ms+' ms</span></div>';}).join('');
  out.innerHTML='<div class="card"><span class="st">'+esc(d.status)+'</span><pre>'+esc(typeof d.answer==='string'?d.answer:JSON.stringify(d.answer,null,2))+'</pre>'
   +'<p>'+esc(d.explanation)+'</p><p class="mut">Citations: '+esc(d.citations.join(', '))+'</p>'
   +'<p class="mut">'+d.input_tokens+' input + '+d.output_tokens+' output tokens · '+d.latency_ms+' ms · '+d.llm_calls+' LLM calls</p></div>'
   +'<div class="card"><b>Trace</b>'+steps+'</div>';
 }catch(err){out.innerHTML='<div class="card">'+esc(err)+'</div>';}};
</script></main></body></html>"""


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=8028, debug=False)

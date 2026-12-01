"""The agent loop.

  question -> LLM plans and emits a batch of tool calls -> tools run installed
  TigerGraph queries -> results go back to the LLM -> it either calls more
  tools or writes the final answer (status, answer, explanation, citations).

The trace is written while the loop runs: one step per LLM call (with its
tokens) and one step per TigerGraph query (query name, params, rows, ms, and
the same timestamp that goes into logs/tigergraph_queries.jsonl).
"""
import inspect
import json
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor

from r2 import settings
from r2.llm import LLM, LLMError, parse_json
from r2.prompts import BAD_JSON, FORCE_FINAL, system_prompt
from r2.text import name_key
from r2.tools import CATALOGUE, Tools

VALID_STATUS = {"answered", "partial", "not_in_corpus"}

# Two or more capitalised words in a row: a person, place or title.
_NAME_RE = re.compile(r"[A-ZÀ-ÞĀ-Ž][\w'’.\-]*(?:\s+(?:de |van |von |der |da |dos |del |la |le )?"
                      r"[A-ZÀ-ÞĀ-Ž][\w'’.\-]*)+")


_LEAD = {"no", "yes", "the", "a", "an", "it", "he", "she", "they", "both", "according", "after", "before",
         "in", "on", "at", "as", "however", "this", "that", "these", "those", "only", "neither", "while",
         "although", "because", "since", "official", "officially", "provisional", "gold", "silver", "bronze",
         "men's", "women's", "mixed", "summer", "winter", "olympic", "olympics", "games"}


def _strings(obj):
    if isinstance(obj, str):
        yield obj
    elif isinstance(obj, dict):
        for v in obj.values():
            yield from _strings(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from _strings(v)


def ungrounded_names(answer, evidence_key):
    """Names in the answer that occur in no tool result (zero-token check)."""
    bad = []
    for s in _strings(answer):
        for m in _NAME_RE.finditer(s):
            for piece in re.split(r"[.;:]\s+", m.group(0)):
                words = piece.split()
                while words and words[0].lower() in _LEAD:
                    words.pop(0)
                if len(words) < 2:
                    continue
                k = name_key(" ".join(words))
                if len(k) < 5 or f" {k} " in evidence_key:
                    continue
                name = " ".join(words)
                if name not in bad:
                    bad.append(name)
    return bad


# Typographic look-alikes some models emit (non-breaking hyphen, narrow no-break
# space ...). Replaced so answers match the corpus spelling.
_TYPO = str.maketrans({"‐": "-", "‑": "-", "‒": "-", " ": " ", " ": " ",
                       " ": " ", "​": ""})


def _plain(obj):
    if isinstance(obj, str):
        return obj.translate(_TYPO)
    if isinstance(obj, list):
        return [_plain(v) for v in obj]
    if isinstance(obj, dict):
        return {_plain(k): _plain(v) for k, v in obj.items()}
    return obj


_GENERIC_KEYS = {"men", "women", "mixed", "men s", "women s", "open", "team", "individual"}


def evidence_citations(answer, evidence, cap=40):
    """Documents behind the structured result rows the answer actually uses:
    a row counts when every one of its keys (entity name, NOC, event name,
    year) appears in the answer. Zero tokens; deterministic."""
    def flat(o):
        if isinstance(o, dict):
            for k, v in o.items():
                yield str(k)
                yield from flat(v)
        elif isinstance(o, list):
            for v in o:
                yield from flat(v)
        elif o is not None and not isinstance(o, bool):
            yield str(o)
    text = " " + name_key(" ".join(flat(answer))) + " "
    out = []
    for keys, docs in evidence:
        ks = [name_key(k) for k in keys if k]
        noc = [k for k in keys if k and len(k) == 3 and k.isalpha() and k.isupper()]
        if not ks or any(k in _GENERIC_KEYS or (len(k) < 5 and not k.isdigit() and len(noc) == 0) for k in ks):
            continue
        if all(f" {k} " in text for k in ks):
            for d in docs:
                if d not in out:
                    out.append(d)
        if len(out) >= cap:
            break
    return out


class Trace:
    def __init__(self):
        self.steps = []
        self._lock = threading.Lock()

    def add(self, **kw):
        with self._lock:
            kw = {"step": len(self.steps) + 1, **kw}
            self.steps.append(kw)
        return kw


def _clip_json(obj, budget):
    s = json.dumps(obj, ensure_ascii=False, separators=(",", ":"))
    if len(s) <= budget:
        return s
    return s[:budget] + f' …[truncated {len(s) - budget} chars]'


class Agent:
    def __init__(self, tg, llm=None):
        self.tg = tg
        self.llm = llm or LLM()
        self.system = system_prompt()

    def answer(self, question, qid="", run_id=""):
        t_start = time.perf_counter()
        trace = Trace()
        self.tg.context.update({"run_id": run_id, "qid": qid})

        def hook(tool, entry):
            trace.add(tool=tool, tigergraph=True, query=entry["query"], params=entry["params"],
                      rows=entry["rows"], ms=entry["ms"], ts=entry["ts"], call_id=entry["call_id"],
                      ok=entry["ok"])

        tools = Tools(self.tg, hook)
        messages = [{"role": "system", "content": self.system},
                    {"role": "user", "content": f"Question: {question}\n\nRespond with your plan and the tool "
                                                f"calls to make (not a final answer yet)."}]
        final, done_calls = None, {}
        tin = tout = n_llm = 0
        wait_ms = 0               # time spent waiting on the provider's rate limit
        error = ""
        evidence = []             # every tool result string shown to the LLM
        verified = False
        for rnd in range(1, settings.MAX_AGENT_ROUNDS + 2):
            last_round = rnd > settings.MAX_AGENT_ROUNDS
            if last_round:
                messages.append({"role": "user", "content": FORCE_FINAL})
            try:
                text, i, o, ms = self.llm.chat(messages)
            except LLMError as e:
                error = str(e)
                trace.add(tool="llm_error", tigergraph=False, ms=0, error=error[:300])
                break
            tin, tout, n_llm = tin + i, tout + o, n_llm + 1
            w = getattr(self.llm, "last_wait_ms", 0) or 0
            wait_ms += w
            try:
                msg = parse_json(text)
            except ValueError:
                msg = None
            kind = "llm_answer" if (msg and "final" in msg) else ("plan" if rnd == 1 else "reason")
            step = trace.add(tool=kind, tigergraph=False, input_tokens=i, output_tokens=o, ms=ms)
            if w:
                step["rate_limit_wait_ms"] = w
            if msg is None:
                step["note"] = "unparseable completion; asked again: " + text[:160]
                messages.append({"role": "assistant", "content": text[:2000]})
                messages.append({"role": "user", "content": BAD_JSON})
                continue
            if "final" in msg:
                cand = msg["final"] if isinstance(msg["final"], dict) else {}
                n_tg = sum(1 for s in trace.steps if s.get("tigergraph"))
                problem = ""
                if n_tg == 0 and not last_round:
                    problem = ("You answered without querying the graph. Nothing is known until a tool "
                               "returns it: call the relevant tools first.")
                elif not verified and cand.get("status") != "not_in_corpus" and not last_round:
                    t0 = time.perf_counter()
                    # tool results are JSON text: turn escaped line breaks / quotes back into
                    # spaces, or "\nKateryna" would normalise to "nkateryna" and a real name
                    # at the start of a line would look ungrounded
                    raw = re.sub(r'\\[ntr"\\/]', " ", " ".join(evidence))
                    ev_key = " " + name_key(raw) + " "
                    bad = ungrounded_names(cand.get("answer"), ev_key)
                    verified = True
                    trace.add(tool="verify_grounding", tigergraph=False, ms=int((time.perf_counter() - t0) * 1000),
                              ungrounded=bad)
                    if bad:
                        problem = (f"Verification failed: these names in your answer appear in NO tool result: "
                                   f"{bad}. They are not supported by the corpus. Remove or correct them; if a "
                                   "requested fact is missing, use status partial or not_in_corpus.")
                if problem:
                    messages.append({"role": "assistant", "content": json.dumps(msg, ensure_ascii=False)})
                    messages.append({"role": "user", "content": problem})
                    continue
                final = msg["final"]
                break
            if last_round:
                break
            actions = msg.get("actions") or []
            if msg.get("plan"):
                step["plan"] = str(msg["plan"])[:400]
            if not actions:
                messages.append({"role": "assistant", "content": text})
                messages.append({"role": "user", "content": "No actions given. Call tools or give the final answer."})
                continue
            results = self._run_actions(tools, actions[:8], done_calls)
            evidence.extend(results)
            messages.append({"role": "assistant", "content": json.dumps(msg, ensure_ascii=False)})
            messages.append({"role": "user", "content": "Tool results:\n" + "\n\n".join(results)})

        out = self._finalise(final, tools, error)
        out["input_tokens"], out["output_tokens"] = tin, tout
        out["latency_ms"] = int((time.perf_counter() - t_start) * 1000)   # wall clock, waits included
        out["rate_limit_wait_ms"] = wait_ms
        out["llm_calls"] = n_llm
        out["trace"] = trace.steps
        return out

    def _run_actions(self, tools, actions, done_calls):
        """Run one round's tool calls. Independent calls run concurrently;
        their trace steps are numbered in completion order."""
        jobs = []
        for a in actions:
            name = (a or {}).get("tool", "")
            args = (a or {}).get("args") or {}
            if name not in CATALOGUE or not hasattr(tools, name):
                jobs.append((name, args, None, f"unknown tool '{name}'"))
                continue
            fn = getattr(tools, name)
            allowed = set(inspect.signature(fn).parameters)
            args = {k: v for k, v in args.items() if k in allowed}
            key = name + json.dumps(args, sort_keys=True, ensure_ascii=False)
            if key in done_calls:
                jobs.append((name, args, None, "already run with these arguments; see the earlier result"))
                continue
            done_calls[key] = True
            jobs.append((name, args, fn, None))

        def run(job):
            name, args, fn, err = job
            if fn is None:
                return {"error": err}
            try:
                return fn(**args)
            except Exception as e:
                return {"error": f"{type(e).__name__}: {str(e)[:300]}"}

        with ThreadPoolExecutor(max_workers=4) as ex:
            outs = list(ex.map(run, jobs))
        budget = settings.TOOL_RESULT_CHAR_BUDGET
        return [f"[{name}({json.dumps(args, ensure_ascii=False)})]\n{_clip_json(o, budget)}"
                for (name, args, _, _), o in zip(jobs, outs)]

    @staticmethod
    def _finalise(final, tools, error):
        if not isinstance(final, dict):
            return {"status": "not_in_corpus", "answer": None,
                    "explanation": "The agent did not reach a supported answer"
                                   + (f" ({error[:160]})" if error else "") + ".",
                    "citations": []}
        status = str(final.get("status", "")).strip().lower().replace(" ", "_")
        if status not in VALID_STATUS:
            status = "partial" if final.get("answer") not in (None, "", [], {}) else "not_in_corpus"
        answer = _plain(final.get("answer"))
        if isinstance(answer, bool):
            # a bare true/false loses the facts that justify it
            answer = ("Yes. " if answer else "No. ") + str(final.get("explanation", "")).strip()
        if answer in (None, "", [], {}):
            status = "not_in_corpus"     # an empty answer cannot be "answered"/"partial"
        if status == "not_in_corpus":
            answer = None
        cites = []
        for c in final.get("citations") or []:
            c = str(c).strip()
            if c in tools.seen_docs and c not in cites:
                cites.append(c)        # only documents the tools actually returned
        if status != "not_in_corpus":
            for d in evidence_citations(answer, tools.evidence):
                if d in tools.seen_docs and d not in cites:
                    cites.append(d)
        return {"status": status, "answer": answer,
                "explanation": _plain(str(final.get("explanation", "")).strip()), "citations": cites}

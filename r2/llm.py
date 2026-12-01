"""One chat-completion call, with exact token accounting.

Works with any OpenAI-compatible endpoint (Groq, OpenAI, OpenRouter, Together,
Gemini, Anthropic's compatibility endpoint, Ollama). The provider is chosen in
.env; nothing else in the code depends on it.
"""
import json
import re
import threading
import time
from collections import deque

from r2 import settings

_pace_lock = threading.Lock()
_window = deque()          # (t, tokens) for client-side tokens-per-minute pacing


class LLMError(RuntimeError):
    pass


class QuotaExhausted(Exception):
    """Every configured key is out of its daily quota. Deliberately not an
    LLMError: the run stops (and can be resumed) instead of recording a
    non-answer for the question."""


class LLM:
    def __init__(self):
        from openai import OpenAI
        if not settings.LLM_BASE_URL:
            raise LLMError("LLM_BASE_URL is empty: set LLM_PROVIDER (or LLM_BASE_URL) in .env")
        self._OpenAI = OpenAI
        self.key_index = 0
        self.client = self._client(settings.LLM_API_KEYS[0])
        self.model = settings.LLM_MODEL

    def _client(self, key):
        return self._OpenAI(base_url=settings.LLM_BASE_URL, api_key=key, timeout=120, max_retries=0)

    def _next_key(self):
        """Switch to the next fallback key after a per-day quota error."""
        if self.key_index + 1 >= len(settings.LLM_API_KEYS):
            return False
        self.key_index += 1
        self.client = self._client(settings.LLM_API_KEYS[self.key_index])
        with _pace_lock:
            _window.clear()        # the new key has its own per-minute window
        print(f"[llm] daily quota reached; switched to fallback key #{self.key_index}", flush=True)
        return True

    def _pace(self, expected):
        """Wait until the rolling 60 s token window has room. Returns ms waited."""
        tpm = settings.LLM_TOKENS_PER_MINUTE
        if tpm <= 0:
            return 0
        t0 = time.perf_counter()
        with _pace_lock:
            while True:
                now = time.time()
                while _window and now - _window[0][0] > 60:
                    _window.popleft()
                used = sum(t for _, t in _window)
                if used + expected <= tpm or not _window:
                    return int((time.perf_counter() - t0) * 1000)
                time.sleep(min(5, 60 - (now - _window[0][0]) + 0.1))

    def chat(self, messages, max_tokens=None, json_mode=True):
        """-> (text, input_tokens, output_tokens, ms). Retries on 429 / 5xx;
        tokens of every attempt that returned usage are counted."""
        max_tokens = max_tokens or settings.LLM_MAX_OUTPUT_TOKENS
        approx_in = sum(len(m["content"]) for m in messages) // 4
        kw = dict(model=self.model, messages=messages, temperature=settings.LLM_TEMPERATURE,
                  max_tokens=max_tokens)
        extra = {}
        if settings.LLM_SEED and settings.LLM_PROVIDER not in ("anthropic",):
            kw["seed"] = settings.LLM_SEED
        if json_mode and settings.LLM_PROVIDER not in ("anthropic", "ollama"):
            kw["response_format"] = {"type": "json_object"}
        if settings.LLM_REASONING_EFFORT and re.search(r"gpt-oss|o\d|gpt-5|gemini", self.model):
            extra["reasoning_effort"] = settings.LLM_REASONING_EFFORT
        if extra:
            kw["extra_body"] = extra
        tin = tout = 0
        t0 = time.perf_counter()
        last = None
        self.last_wait_ms = 0      # client-side rate-limit waits, excluded from the call's ms
        for attempt in range(6):
            self.last_wait_ms += self._pace(approx_in + 600)
            try:
                r = self.client.chat.completions.create(**kw)
                u = r.usage
                p_tok = getattr(u, "prompt_tokens", 0) or 0
                c_tok = getattr(u, "completion_tokens", 0) or 0
                t_tok = getattr(u, "total_tokens", 0) or 0
                tin += p_tok
                # Some providers (Gemini's OpenAI endpoint) leave billed thinking
                # tokens out of completion_tokens; they are in total_tokens.
                tout += max(c_tok, t_tok - p_tok)
                with _pace_lock:
                    _window.append((time.time(), (getattr(u, "total_tokens", 0) or 0)))
                text = r.choices[0].message.content or ""
                if not text.strip() and attempt < 2:
                    last = "empty completion"
                    # reasoning models sometimes return no content in JSON mode
                    if "response_format" in kw:
                        kw.pop("response_format")
                    else:
                        kw["max_tokens"] = int(kw["max_tokens"] * 1.5)
                    continue
                return text, tin, tout, int((time.perf_counter() - t0) * 1000) - self.last_wait_ms
            except Exception as e:
                last = e
                msg = str(e)
                status = getattr(e, "status_code", None)
                if "response_format" in msg and "response_format" in kw:
                    kw.pop("response_format")        # provider without JSON mode
                    continue
                if "json_validate_failed" in msg or "failed_generation" in msg:
                    kw.pop("response_format", None)
                    continue
                if "seed" in msg and "seed" in kw:
                    kw.pop("seed")
                    continue
                if "reasoning_effort" in msg and "extra_body" in kw:
                    kw.pop("extra_body")
                    continue
                if status == 429 and re.search(r"per day|TPD|RPD", msg):
                    if self._next_key():
                        continue
                    raise QuotaExhausted(msg[:300])
                transient = type(e).__name__ in ("APITimeoutError", "APIConnectionError") or re.search(
                    r"rate|timeout|timed out|connection|unavailable|overloaded", msg.lower())
                if status in (429, 500, 502, 503, 504) or transient:
                    wait = _retry_after(e) or min(60, 4 * 2 ** attempt)
                    time.sleep(wait)
                    self.last_wait_ms += int(wait * 1000)
                    continue
                raise LLMError(f"{type(e).__name__}: {msg[:400]}")
        raise LLMError(f"LLM call failed after retries: {last}")


def _retry_after(e):
    try:
        h = e.response.headers
        v = h.get("retry-after")
        if v:
            return min(90, float(v) + 0.5)
    except Exception:
        pass
    return None


def parse_json(text):
    """First JSON object in a completion (tolerates code fences / prose)."""
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text)
    try:
        return json.loads(text)
    except Exception:
        pass
    start = text.find("{")
    while start != -1:
        depth = 0
        in_str = esc = False
        for i in range(start, len(text)):
            c = text[i]
            if in_str:
                if esc:
                    esc = False
                elif c == "\\":
                    esc = True
                elif c == '"':
                    in_str = False
            elif c == '"':
                in_str = True
            elif c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
                if depth == 0:
                    try:
                        return json.loads(text[start:i + 1])
                    except Exception:
                        break
        start = text.find("{", start + 1)
    raise ValueError("no JSON object in completion")

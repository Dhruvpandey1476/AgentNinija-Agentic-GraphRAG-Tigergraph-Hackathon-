"""TigerGraph connection + the query log the brief asks for.

Every installed-query call made while answering goes through TG.run(), which
appends one JSON line to logs/tigergraph_queries.jsonl:

  {"ts": "2026-11-25T10:31:02.114Z", "run_id": ..., "qid": ..., "step": 3,
   "query": "event_dossier", "endpoint": "/query/<graph>/event_dossier",
   "params": {...}, "rows": 7, "ms": 143, "ok": true}

The same ts / query / params / rows / ms go into the answer trace, so the two
can be matched line for line.
"""
import json
import os
import threading
import time
import uuid
from datetime import datetime, timezone

from r2 import settings

_lock = threading.Lock()


def utc_now_iso():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


def count_rows(result):
    """Rows returned = vertices/rows across every PRINTed list in the result."""
    n = 0
    for block in result or []:
        if not isinstance(block, dict):
            continue
        for v in block.values():
            if isinstance(v, list):
                n += len(v)
    return n


class TG:
    def __init__(self, connect_gsql=False):
        import pyTigerGraph as tg
        if not settings.TG_HOST:
            raise RuntimeError("TG_HOST is not set. Copy .env.example to .env and fill in TigerGraph details.")
        host = settings.TG_HOST.rstrip("/")
        cloud = host.startswith("https://") or "tgcloud.io" in host
        kw = dict(host=host, graphname=settings.TG_GRAPH, username=settings.TG_USERNAME,
                  password=settings.TG_PASSWORD or "tigergraph", tgCloud=cloud)
        if settings.TG_SECRET:
            kw["gsqlSecret"] = settings.TG_SECRET
        if settings.TG_RESTPP_PORT:
            kw["restppPort"] = settings.TG_RESTPP_PORT
        if settings.TG_GS_PORT:
            kw["gsPort"] = settings.TG_GS_PORT
        self.conn = tg.TigerGraphConnection(**kw)
        self.context = {"run_id": "", "qid": "", "step": None}
        self._token_ok = False
        self.refresh_token()

    def refresh_token(self):
        try:
            if settings.TG_SECRET:
                self.conn.getToken(settings.TG_SECRET)
            else:
                self.conn.getToken()
            self._token_ok = True
        except Exception as e:  # graph may not exist yet during build
            self._token_ok = False
            self._token_err = e

    # -- answer-time queries ---------------------------------------------------
    def run(self, query, params=None, log=True):
        params = {k: v for k, v in (params or {}).items()}
        ts = utc_now_iso()
        t0 = time.perf_counter()
        ok, err, result = True, "", None
        try:
            result = self._run(query, params)
        except Exception as e:
            msg = str(e)
            if "token" in msg.lower() or "401" in msg or "expired" in msg.lower():
                self.refresh_token()
                try:
                    result = self._run(query, params)
                except Exception as e2:
                    ok, err = False, f"{type(e2).__name__}: {e2}"
            else:
                ok, err = False, f"{type(e).__name__}: {e}"
        ms = int((time.perf_counter() - t0) * 1000)
        rows = count_rows(result) if ok else 0
        entry = {"ts": ts, "call_id": uuid.uuid4().hex[:12], "run_id": self.context.get("run_id", ""), "qid": self.context.get("qid", ""),
                 "step": self.context.get("step"), "query": query,
                 "endpoint": f"/query/{settings.TG_GRAPH}/{query}", "params": params,
                 "rows": rows, "ms": ms, "ok": ok}
        if err:
            entry["error"] = err[:500]
        if log:
            self._log(entry)
        if not ok:
            ex = RuntimeError(f"TigerGraph query {query} failed: {err}")
            ex.entry = entry
            raise ex
        return result, entry

    def _run(self, query, params):
        # Direct RESTPP GET instead of conn.runInstalledQuery: pyTigerGraph 2.0.4
        # URL-encodes values twice, so a LIKE pattern "%a%" arrived as "%25a%25"
        # and matched nothing. Here every value is encoded exactly once and
        # SET<STRING> parameters are sent as repeated keys.
        import requests
        from urllib.parse import quote, urlencode
        flat = []
        for k, v in params.items():
            for x in (v if isinstance(v, (list, tuple, set)) else [v]):
                flat.append((k, str(x).lower() if isinstance(x, bool) else x))
        url = f"{self.conn.restppUrl}/query/{settings.TG_GRAPH}/{query}"
        r = requests.get(url, params=urlencode(flat, doseq=True, quote_via=quote), headers={  # space -> %20
            **self.conn.authHeader, "GSQL-TIMEOUT": str(settings.TG_TIMEOUT_S * 1000)},
            timeout=settings.TG_TIMEOUT_S + 10)
        try:
            body = r.json() if r.content else {}
        except ValueError:     # an HTML/redirect page: the workspace is stopped or starting
            raise RuntimeError(f"HTTP {r.status_code}: TigerGraph returned a non-JSON page "
                               f"(workspace stopped or starting?)")
        if r.status_code >= 400 or body.get("error"):
            raise RuntimeError(f"HTTP {r.status_code}: {str(body.get('message') or r.text)[:300]}")
        return body.get("results", [])

    def _log(self, entry):
        os.makedirs(os.path.dirname(settings.TG_QUERY_LOG), exist_ok=True)
        with _lock, open(settings.TG_QUERY_LOG, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    # -- build-time helpers ------------------------------------------------------
    def gsql(self, text):
        out = self.conn.gsql(text)
        return out if isinstance(out, str) else json.dumps(out)

    def upsert(self, payload):
        """payload = {"vertices": {...}, "edges": {...}} in RESTPP format."""
        return self.conn.upsertData(json.dumps(payload))

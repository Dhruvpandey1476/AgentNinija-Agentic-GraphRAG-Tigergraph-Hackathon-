"""Print every tool's output on the real corpus, via the test double.
    python tests/smoke_tools.py path/to/corpus.jsonl"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.stdout.reconfigure(encoding="utf-8")
from tests.fake_tigergraph import FakeTG   # noqa: E402
from r2.tools import Tools                 # noqa: E402

tg = FakeTG(sys.argv[1])
steps = []
T = Tools(tg, lambda tool, e: steps.append((tool, e["query"], e["rows"])))


def show(tool_name, **kw):
    out = getattr(T, tool_name)(**kw)
    s = json.dumps(out, ensure_ascii=False)
    print(f"\n### {tool_name}({kw}) [{len(s)} chars]\n{s[:1400]}", flush=True)


show("athlete_record", name="Martin Fourcade")
show("athlete_record", name="Tolliver")
show("games_neighbors", year=2024, season="Summer")
show("event_evidence", sport="Cycling", event="women's omnium", year=2028)
show("search_text", query="July 28 claim 38 athletes competed", doc_kind="source_record")
show("search_text", query="Cocoon directed")
show("film_search", director="Ron Howard")
show("office_search", person="James G. Martin")
print(steps)

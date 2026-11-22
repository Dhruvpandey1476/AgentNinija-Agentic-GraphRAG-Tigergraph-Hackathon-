"""Offline tests for the Round 2 system (no TigerGraph, no LLM).

    pytest tests/test_r2.py                       # unit tests only
    R2_CORPUS=path/to/corpus.jsonl pytest tests/test_r2.py   # + corpus tests
"""
import json
import os

import pytest

from r2.agent import ungrounded_names
from r2.metrics import summarise
from r2.parse import authority_of, parse_money, parse_published
from r2.score import score_one
from r2.text import event_tokens, name_key
from r2.tools import match_names

CORPUS = os.environ.get("R2_CORPUS") or os.path.join(os.path.dirname(__file__), "..", "corpus.jsonl")


# ---------------------------------------------------------------- text
def test_gender_tokens_never_cross():
    assert "men" not in event_tokens("Women's 100 metres")
    assert event_tokens("women's 10 m air pistol") == event_tokens("Women's 10 metre air pistol")
    assert event_tokens("Men's 10,000 metres") == ["men", "10000", "m"]


def test_name_key_folds_diacritics():
    assert name_key("Ole Einar Bjørndalen") == "ole einar bjorndalen"
    assert name_key("Áron Szilágyi") == "aron szilagyi"


# ---------------------------------------------------------------- matcher
NAMES = ["Men's 100 metres", "Women's 100 metres", "Men's 4 × 100 metres relay", "Women's floor",
         "Men's floor", "Men's slalom", "Men's giant slalom", "Women's 4 × 400 metres relay"]


@pytest.mark.parametrize("query,expected", [
    ("men's 100 m", ["Men's 100 metres"]),
    ("women's floor exercise", ["Women's floor"]),
    ("men's slalom", ["Men's slalom"]),
])
def test_match_resolves(query, expected):
    assert match_names(query, NAMES)[0] == expected


@pytest.mark.parametrize("query", ["women's 4 × 100 metres relay", "women's marathon", "men's +100 kg"])
def test_match_refuses_wrong_event(query):
    assert match_names(query, NAMES)[0] == []


# ---------------------------------------------------------------- sources
@pytest.mark.parametrize("source,rank", [
    ("LA28 athletics photo-finish jury (signed result)", 5),
    ("LA28 competition director (binding safety bulletin)", 5),
    ("Venue scoreboard operator", 3),
    ("LA28 ticketing (automated email)", 3),
    ("Range Report (sports newsletter)", 2),
    ("Fan schedule blog", 1),
    ("Trackside Notes (spectator blog)", 1),
])
def test_authority(source, rank):
    assert authority_of(source)[0] == rank


def test_published_to_utc():
    assert parse_published("2028-07-23 22:15 PDT (UTC−07:00)")[0] == "2028-07-24T05:15Z"
    assert parse_published("2029-01-20 10:00 CET (UTC+01:00)")[0] == "2029-01-20T09:00Z"


def test_money():
    assert parse_money("$11 million") == (11e6, "USD")
    assert parse_money("$65–70million")[0] == 65e6
    assert parse_money("$1.058 billion")[0] == pytest.approx(1.058e9)


# ---------------------------------------------------------------- grounding
def test_grounding_flags_invented_name():
    ev = " " + name_key("gold=Keiji Suzuki (JPN) Teddy Riner") + " "
    assert ungrounded_names([{"gold": "Saeid Mollaei"}, {"gold": "Teddy Riner"}], ev) == ["Saeid Mollaei"]
    assert ungrounded_names("No. The record names Teddy Riner.", ev) == []


# ---------------------------------------------------------------- scoring / metrics
def test_score_not_in_corpus():
    g = {"status": "not_in_corpus", "answer": None}
    assert score_one(g, {"status": "not_in_corpus"})[0] == 1
    assert score_one(g, {"status": "answered", "answer": "X"})[0] == 0


def test_score_facts():
    g = {"status": "answered", "answer": {"noc": "JPN", "golds": 8}}
    assert score_one(g, {"status": "answered", "answer": "Japan (JPN), 8 golds"})[0] == 1
    assert score_one(g, {"status": "answered", "answer": "Japan (JPN), 9 golds"})[0] == 0.5


def test_metrics_recompute():
    rows = [{"status": "answered", "input_tokens": 100, "output_tokens": 10, "latency_ms": 1000,
             "trace": [{"tool": "plan"}, {"tool": "x", "tigergraph": True}, {"tool": "llm_answer"}]},
            {"status": "not_in_corpus", "input_tokens": 50, "output_tokens": 5, "latency_ms": 3000,
             "trace": [{"tool": "plan"}, {"tool": "x", "tigergraph": True}, {"tool": "llm_answer"}]}]
    m = summarise(rows, None, None, 1.0, 1.0)
    assert m["input_tokens_total"] == 150 and m["llm_calls_per_question_avg"] == 2
    assert m["tigergraph_queries_per_question_avg"] == 1 and m["latency_ms_p50"] == 2000
    assert m["not_in_corpus_answers"] == 1 and m["cost_usd_total"] == 0.0002


# ---------------------------------------------------------------- corpus
@pytest.fixture(scope="module")
def graph():
    if not os.path.exists(CORPUS):
        pytest.skip("corpus.jsonl not found (set R2_CORPUS)")
    from r2.parse import parse_corpus
    return parse_corpus(CORPUS)


def test_corpus_counts(graph):
    assert len(graph["documents"]) == 3530
    assert len(graph["events"]) == 2702
    assert len(graph["sources"]) == 39


def test_source_links(graph):
    by = {s["doc_id"]: s for s in graph["sources"]}
    ev = {e["doc_id"]: e["event_name"] for e in graph["events"]}
    assert [ev[i] for i in by["SYN-LA28-S031"]["event_ids"]] == ["Men's 100 metres"]
    assert "maja nyborg" in by["SYN-LA28-S032"]["athlete_ids"]
    # a generic name ('Women's individual') links only to the sport named in the record
    assert all(e.startswith("SYN-LA28-") for e in by["SYN-LA28-S028"]["event_ids"])


def test_office_slots_inherit(graph):
    hunt = [t for t in graph["terms"] if t["holder"] == "Jim Hunt"]
    assert sum(t["office"].startswith("69th and 71st Governor") for t in hunt) == 2

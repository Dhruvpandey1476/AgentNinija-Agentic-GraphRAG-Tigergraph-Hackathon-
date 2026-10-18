# Project context (paste into ChatGPT)

Paste everything below the line into a new chat. It is self-contained — it
does not assume access to the repo.

---

You are helping me with a hackathon project I built. Here is the complete
context. Treat every number as measured, not estimated; do not invent figures,
and if I ask something this doesn't cover, say so rather than guessing.

## What it is

**Agentic GraphRAG on TigerGraph.** A three-pipeline benchmark over ~3,000
Wikipedia Olympic event pages, built for the TigerGraph Agentic GraphRAG
hackathon. Repo: https://github.com/Dhruvpandey1476/Agentic-GraphRAG

The thesis in one sentence: **a compiled graph query can be perfectly valid —
real filters, real rows, real citations — and still answer a different question
than the one asked**, so the system verifies each compiled query *against the
question* before trusting it.

The motivating case: *"Which athletics event at the 2008 Summer Olympics had
the highest number of competitors?"* compiled to an aggregation over athletics
at that edition. Valid query, real filters both named in the question, 43 real
rows with citable IDs. It answered **43** — the number of athletics events —
to a question asking for an event's name. Every structural check passed.

## Stack

- **Graph**: TigerGraph Savanna 4.2.5, graph `HackathonGraph`
- **LLM**: Llama 3 8B Instruct via Ollama (`llama3:latest`, Q4_0), temperature
  0, identical across all three pipelines
- **Embeddings**: nomic-embed-text, 768-dim, stored as a `LIST<DOUBLE>`
  attribute on Chunk vertices; cosine computed client-side with numpy. **No
  separate vector DB** — TigerGraph is the store.
- **Server**: Flask (`server.py`), one endpoint per pipeline
- 47 tests

## Graph schema

```
VERTEX OlympicEvent(doc_id, title, discipline, event_name, games_id, venue,
                    date, competitors, nations, teams, win_value,
                    gold_name, gold_noc, silver_name, silver_noc, ...)
VERTEX GamesEdition(games_id, year, season, edition_index, prev_id, next_id)
VERTEX Discipline, Document, Chunk(chunk_id, doc_id, text, embedding)

EDGE OlympicEvent -IN_GAMES->       GamesEdition
EDGE OlympicEvent -IN_DISCIPLINE->  Discipline
EDGE GamesEdition -GAMES_SEQUENCE-> GamesEdition
```

Scale: 2,187 OlympicEvent · 20 GamesEdition · 2,951 Document · 9,065 Chunk.
Six installed GSQL queries: `entityLookup`, `kHopNeighborhood`,
`entitySupportingChunks`, `filterOlympicEvents`, `gamesChronology`,
`disciplineEventCounts`.

`GAMES_SEQUENCE` is the edge that justifies a graph: *"the Summer Olympics
immediately before 2016"* is stated in no single document — it's a property of
the chronology, and the walk must skip Winter editions rather than count them.

## The three pipelines

1. **RAG** — embed question → top-k chunks → pack to a token budget → LLM
   answers. One retrieval, one generation.
2. **GraphRAG** — LLM compiles ONE structured query → execute → accept the
   result unconditionally. Cannot feed one query's output into the next.
3. **Agentic GraphRAG** — triage → **verify** → deterministic repair →
   escalate to an LLM plan/act loop only if repair can't help.

All three use the same model, embedder and graph. An earlier version let the
graph pipelines use a deterministic regex compiler while RAG spent LLM tokens;
those numbers were discarded as an unfair comparison.

## The verification layer (the core contribution)

Five deterministic rules, zero tokens, applied to the compiled query spec
before it is trusted:

1. **Literal grounding** — every string the query filters on must appear in the
   question. If not, the compiler invented it.
2. **Numeric grounding** — same for numbers. "More than 41" compiling to
   `min_competitors: 42` is off by one against GSQL's `>` and silently returns
   a smaller count.
3. **Constraint coverage** — if the question names two years and the query used
   one, it answers half the question. Also covers dropped men's/women's
   qualifiers.
4. **Shape validity** — a spec must carry only keys its own type reads;
   otherwise constraints are silently dropped (an aggregation whose discipline
   ended up in an ignored `title` key counted 79 events instead of 8).
5. **Answer-shape grounding** — "which event" wants a name; an aggregation
   returns a count.

Because each diagnostic names *which slot* is wrong, most failures are repaired
by a rule rather than a reasoning loop:

| Diagnostic | Deterministic repair |
|---|---|
| guessed discipline | resolve from the graph (argmax over the edition) |
| threshold not in question | substitute the only stated threshold |
| covers 1 of 2 years | decompose, run per year, compare |
| dropped men's/women's | restore the qualifier |
| count where a name was asked | re-issue same scope as argmax |
| count where an attribute was asked | re-issue as single-event attribute read |
| edition named by description | walk GAMES_SEQUENCE, then query |
| event named by venue + date | re-issue as venue+date lookup |

None of these read a gold answer — only the question string and the graph.

## Results

**Provided 100, controlled (same model all three, temperature 0):**

| Pipeline | Accuracy | Tokens/query | Tokens/correct | Answered | Latency (mean / median) |
|---|---|---|---|---|---|
| RAG | 0.200 | 2,763 | 13,817 | 70% | 11.1s / 11.1s |
| GraphRAG | 0.370 | 1,175 | 3,175 | 97% | 9.2s / 5.8s |
| Agentic GraphRAG | **0.960** | 1,437 | **1,497** | 100% | 11.0s / **4.9s** |

| Question type | n | RAG | GraphRAG | Agentic |
|---|---|---|---|---|
| aggregation | 21 | 0.00 | 0.62 | 1.00 |
| lookup | 19 | 0.79 | 0.26 | 0.95 |
| multi_hop | 28 | 0.11 | 0.11 | 0.96 |
| superlative | 10 | 0.00 | 1.00 | 1.00 |
| temporal | 22 | 0.09 | 0.27 | 0.91 |

Agentic behaviour: 3.86 avg steps, 84% escalation rate, **16 of 100 resolved
with zero reasoning tokens**, 2.69 avg strategy changes, 3.43 avg citations.
Methods used: graph_query 100, verify 100, replan_structural 43,
repair_literal 21, repair_shape 13, replan 8.

**Headline:** the agent uses *fewer tokens than plain RAG* (1,437 vs 2,763)
while scoring ~5× higher, because verification and repair are deterministic.

**Chained/stress set (60, adversarial, generated to break the system):**
RAG 0.067 · GraphRAG 0.183 · Agentic 0.483.

**Production config (100, regex fast path ON):** GraphRAG 1.000, Agentic 1.000,
0 tokens for GraphRAG. **Not a like-for-like comparison** — it bypasses the LLM
compiler. Do not quote it against RAG.

**Hidden 50:** ships with **no gold answers**, so there is no accuracy figure.
50/50 answered, 84,483 tokens total, 1,689.7 avg, 70% escalation. Re-running it
after the fixes changed **30 of 50 answers** — e.g. a 2004 tennis question went
from "Serena Williams" (who won no gold that year) to the correct pair.

Grading is **strict normalized exact match** — lowercase, strip punctuation and
whitespace, compare to any accepted gold answer. No LLM judge in published
numbers.

## Known limitations — state these, don't hide them

- **`chained_venue` 0/12** — "among all events held at X, which had the most
  competitors" is a superlative scoped by **venue**, and the `superlative` spec
  takes only discipline + edition. Not expressible; the agent answers from the
  wrong scope. A schema gap, not a reasoning failure.
- **`chained_chronology` 0/12** — requires host-city → Games resolution, which
  the schema doesn't model.
- **Native `vectorSearch()` unused** — embeddings are a vertex attribute with
  client-side cosine. Savanna 4.2.5 supports a native index; the attribute
  isn't declared as one.
- **Tuning caveat** — the repair rules were written after reading failures on
  the provided 100. They are general (question + graph only, never gold
  answers), but that set is a development benchmark, not held-out.

## Bugs found and fixed (useful background)

System: title matching discarded the Games year, returning the 2012 event for a
2016 question; `normalize()` substring matching meant "womens20kilometreswalk"
contained "mens20kilometreswalk" so men's queries returned women's medallists;
`target_year` was exempt from numeric grounding; an aggregation could lose its
discipline into an ignored key; the agent could re-issue a query the verifier
had already rejected and then report its answer.

Harness (arguably worse): the report generator had run names hardcoded to an
older sweep and silently skipped missing files, mixing two models and two
embedders into one table; the submission exporter only *read* a results file
and never ran the hidden set, so the artifact nearly shipped predated every
fix; errored rows were dropped from the accuracy denominator, reporting 0.483
as 0.500. All now fail loudly.

## Repo map

```
src/agents/orchestrator.py     verification rules + deterministic repairs + agent loop
src/agents/query_planner.py    NL → query spec compiler (two-tier)
src/agents/structured_agent.py executes a compiled spec against the graph
src/tigergraph_client.py       RealGraph / MockGraph behind one interface
src/eval/run_benchmark.py      the benchmark, checkpointed and resumable
schema/schema.gsql             vertices and edges
schema/queries.gsql            6 installed GSQL queries
dashboard/index.html           benchmark dashboard (static, no backend)
dashboard/live.html            live query UI, all three pipelines
server.py                      Flask, one endpoint per pipeline
RESULTS.md                     generated by scripts/make_report, never hand-written
BLOG.md  X_POST.md  PITCH.md  QA.md  DEPLOY.md
outputs/submission_hidden.jsonl  50 hidden answers + tokens + full agentic trace
```

## How to help me

Ask what I need before producing long output. When I ask for claims about
results, use only the numbers above. If I ask you to make the project sound
more impressive than these numbers support, push back — the honesty of the
reporting is a feature of this project, and overstating it would undercut the
one thing it's actually about.

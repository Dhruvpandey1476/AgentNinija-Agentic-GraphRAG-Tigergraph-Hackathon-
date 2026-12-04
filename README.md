# Agentic GraphRAG on TigerGraph — Round 2

An agent that answers questions over a 3,530-document corpus by **planning its own TigerGraph queries**,
**weighing sources that disagree**, and **saying honestly what the corpus cannot establish**. Every answer
carries citations and a full trace (each LLM call with its tokens, each TigerGraph query with its params,
rows and time), and every TigerGraph call is also written to a timestamped query log.

![Architecture](docs/architecture_r2.svg)

```bash
./build.sh corpus.jsonl                                   # parse -> schema -> load -> queries -> counts -> vector index
./run.sh questions_public.jsonl answers_public.jsonl      # answers + trace per question, then metrics.json
./run.sh questions_hidden.jsonl answers_hidden.jsonl
python -m r2.check answers_public.jsonl answers_hidden.jsonl   # verify traces / log / metrics agree
./run_pipelines.sh questions_public.jsonl                 # RAG vs GraphRAG vs Agentic GraphRAG
```

Live judging: `python -m r2.run --ask "Who won the women's omnium at LA 2028?"` prints the answer with a
readable trace. `python -m r2.demo` serves the same agent at http://localhost:8028:
- live TigerGraph status and graph size;
- one example question per challenge type;
- the formatted answer with its status;
- every LLM call and TigerGraph query in a timed trace;
- the zero-token checks, plus tokens, latency and cost;
- citations that open the source document, read from TigerGraph.

`./make_submission.sh` gathers the deliverables into `submission/` and verifies them. The submitted code
is tagged **`round2-submission-v2`**.

**Submitted runs** (`gemini-3.8-flash`, all numbers recomputable from the answer files; see `metrics.json`):

| | Public (50) | Hidden (50) |
|---|---|---|
| Accuracy, fact by fact (our scorer, `r2/score.py`) | 96.2% (46 exact) | scored by the organisers |
| Citations vs. published supporting docs | precision 91.5%, recall 97.6% | |
| Status mix (answered / partial / not_in_corpus) | 44 / 2 / 4 | 44 / 1 / 5 |
| Tokens per question (thinking included) | ~8.5k | ~8.9k |
| Latency p50 / p95 | 13.4 s / 37.6 s | 13.2 s / 24.4 s |
| TigerGraph queries / LLM calls per question | 3.4 / 2.4 | 3.8 / 2.3 |
| Cost | $0.38 | $0.40 |

**Three pipelines on the 50 public questions** (same LLM `gemini-3.8-flash` and settings, same answer
prompt rules, same scorer; `outputs/pipelines/comparison.json`, reproduced by `./run_pipelines.sh
questions_public.jsonl`):

| Pipeline | How it retrieves | Accuracy | Exact | Citations P / R | not_in_corpus correct | Tokens / q | Latency p50 / p95 | LLM calls / TigerGraph queries per q | Cost (50 q) |
|---|---|---|---|---|---|---|---|---|---|
| **RAG** | ChromaDB 0.5.15 vector search (gemini-embedding-001, 768-d, 30,483 chunks), top 16 chunks within the same 26k-character context budget as GraphRAG → 1 LLM call | 71.2% | 30 | 78.9% / 80.4% | 4/4 | 7,077 | 4.3 s / 13.9 s | 1 / 0 | $0.31 |
| **GraphRAG** | fixed, non-agentic: deterministic entity linking (sport / Games / names against the graph's own vocabulary), then the linked subgraph from installed GSQL queries (event rows, medal table, an event's editions, repeat champions, athlete / office / film records), in-graph BM25 passages, and `event_dossier` expansion to linked source records → 1 LLM call | 82.6% | 38 | 71.5% / 87.6% | 4/4 | 5,268 | 9.7 s / 14.8 s | 1 / 7.3 | $0.24 |
| **Agentic GraphRAG** | the LLM plans its own TigerGraph tool calls in rounds, then zero-token verification (the submitted run) | **96.2%** | **46** | **91.5% / 97.6%** | 4/4 | 8,545 | 13.4 s / 37.6 s | 2.4 / 3.4 | $0.38 |

What each step adds:
- **RAG → GraphRAG (+11 points, with less context).** Text chunks can't reliably answer "which nation
  won the most…" (a count across events), "nations at each edition" (every edition of one event), or
  "who won the same event twice" (athlete → event → series). The graph returns those facts as
  structured rows from GSQL, so the LLM reads the answer instead of assembling it from chunks.
  GraphRAG wins while reading *less* context than RAG: about 5.0k against 6.8k input tokens per
  question. RAG has the better citation precision (78.9% vs 71.5%), because GraphRAG's subgraph pulls
  in neighbouring documents.
- **GraphRAG → Agentic GraphRAG (+14 points).** GraphRAG always fetches the same neighbourhood with one
  LLM call. The agent *chooses* the query each question needs, asks a follow-up when the first result
  leaves a gap (e.g. finds the edition via `games_neighbors`, then its event), and is verified
  before answering. That costs about 1.6× GraphRAG's tokens.
- All three handle the four not-in-corpus questions honestly, because they share the same evidence
  policy and status rules.

**How fair is this comparison?** Same model, settings, answer rules and scorer for all three. RAG was
never weakened, and after a fairness review it was given the same context budget as GraphRAG (with 8
chunks it scored 60.3%; with 16 it scores 71.2%). Biases that remain, all in favour of the graph
pipelines:
- **The public set was also our development set.** The agent was developed on these questions.
  GraphRAG was improved once (from BM25 + dossier only, 59.1%, to entity-linked subgraph retrieval)
  after seeing where it failed. RAG got no tuning beyond its context budget. Their public scores
  are therefore optimistic relative to RAG's.
- **Citations:** both graph pipelines automatically cite the documents behind the structured rows an
  answer uses. RAG has no structured rows, so there is no equivalent for it; this raises the graph
  pipelines' citation recall.
- **Hidden set:** the baselines were run on the public set only.

Earlier baseline versions and their results are in git history.

---

## 1. How documents become graph data

`r2/parse.py` turns `corpus.jsonl` into typed records **deterministically** (no LLM, ~10 s, same output
every time). `r2/build.py` loads them into TigerGraph. Rules are about *document formats*, never about
questions.

| Document | Detected by | Becomes |
|---|---|---|
| Olympic event article (2,702) | `[Infobox Olympic event]` + title `Sport at the YYYY Season Olympics – Event` | `Event` (competitors, nations, venue, date, medallists incl. tied `gold2/bronze2`), linked to `Games`, `Sport`, `EventSeries`, `Noc`, and `Athlete` (individual events). Synthetic LA 2028 articles also yield `COMPETED` edges from their results tables. |
| LA 2028 source record (39) | synthetic doc with `Source:` and `Published:` lines | `SourceRecord` with publisher, local + UTC publication time, an **authority hint** (5 signed/official decision … 1 unverified blog/fan/spectator, from the `Source:` line) and caution words (*provisional, draft, projected, approx., could not be verified* …). Linked `REPORTS_ON` the events it names and `MENTIONS` the athletes it names. |
| Film (549) | `[Infobox film]` | `Film` with year, director, raw + parsed budget/gross, gross÷budget; `Person -DIRECTOR_OF-> Film` |
| Officeholder (73 → 240 terms) | `[Infobox officeholder]` | one `OfficeTerm` per numbered office slot (dates, duration, predecessor, successor); unlabelled slots continue the office above, as in Wikipedia's template; `Person -HELD->`, `-PRECEDED_BY->`, `-SUCCEEDED_BY->` |
| Every document | — | `Document` (full text) + a **BM25 full-text index stored in the graph**: `Token` vertices (document frequency) and `HAS_TOKEN(tf)` edges. Source records also index their publication date ("published july 28"). |

Graph after loading the corpus (`outputs/graph_counts.json` is written from TigerGraph by `build.sh`):

| Vertices | | Edges | |
|---|---|---|---|
| Document | 3,530 | HAS_TOKEN | 1,123,353 |
| Token | 111,059 | MEDAL_FOR | 7,751 |
| Athlete | 6,383 | WON | 7,140 |
| Event | 2,702 | DESCRIBES | 3,530 |
| Person | 838 | AT_GAMES / OF_SPORT / IN_SERIES | 2,702 each |
| EventSeries | 645 | COMPETED | 1,337 |
| Film | 549 | DIRECTOR_OF | 563 |
| OfficeTerm | 240 | HELD / PRECEDED_BY / SUCCEEDED_BY | 240 / 224 / 222 |
| Noc | 145 | MENTIONS / REPORTS_ON | 41 / 34 |
| Sport | 48 | NEXT_GAMES / NEXT_EDITION | 23 / 22 |
| SourceRecord | 39 | | |
| Games | 24 | | |

(126,202 vertices, 1,152,586 edges; the expected counts are also in `outputs/build_manifest.json`.)

The schema (`gsql/schema.gsql`) is graph-local, so it never collides with other graphs in the workspace.

## 2. The agent's tools

Each tool runs one or more **installed GSQL queries** (`gsql/queries.gsql`); Python only resolves loosely
worded names to graph keys and does arithmetic the LLM should not do in its head (max/min, ratios).

| Tool | Installed queries | Graph work |
|---|---|---|
| `find_events` | `events_by` | events of a sport / Games, optional event description, sort + min/max |
| `event_trend` | `series_list`, `series_events` | `EventSeries -IN_SERIES-> Event` across every edition |
| `medal_table` | `medal_table` | `Event -MEDAL_FOR-> Noc`, counted per NOC |
| `top_athletes` | `top_athletes` | `Event <-WON- Athlete`, counted per athlete |
| `repeat_champions` | `repeat_champions` | `Athlete -WON(gold)-> Event -IN_SERIES->` grouped per series |
| `athlete_record` | `athlete_search`, `athlete_record` | `WON`, `COMPETED`, team medal strings, `<-MENTIONS- SourceRecord` |
| `games_neighbors` | `games_neighbors` | `NEXT_EDITION` / `NEXT_GAMES` and their reverse edges |
| `event_evidence` | `event_dossier`, `get_documents` | event + article + every source record linked **directly** (`REPORTS_ON`) **or via its athletes** (`Event <-WON/COMPETED- Athlete <-MENTIONS- SourceRecord`), sorted by publication time |
| `search_text` | `text_search`, `get_documents`, `get_sources` | BM25 over `Token -HAS_TOKEN-> Document`, then the best passages (long blocks ranked sentence by sentence, so a fact deep in an article is not clipped away) |
| `read_document` | `get_documents` | a document, or its passages relevant to a focus |
| `film_search` | `film_search` | `Film` by director/title, plus `Person -DIRECTOR_OF->` |
| `office_search` | `office_search` | terms + one hop to the predecessors'/successors' terms |

Event names are resolved by token overlap with **hard constraints**: gender words and numbers must agree
(`men` never matches `women`; `4 × 100` never matches `100`); a query word counts only if it occurs in the
sport's event vocabulary (so "floor *exercise*" → `Women's floor`, but "women's 4 × 100 m relay" at 2028 →
*no such event*, which is what lets the agent answer `not_in_corpus` instead of a neighbouring event).

## 3. How the agent decides what to do next

`r2/agent.py`, one loop per question (≤ 5 rounds, `gemini-3.8-flash`, temperature 0; typically 2 LLM calls
and 3–4 TigerGraph queries):

1. **Plan** — the LLM reads the question and the tool catalogue and returns
   `{"plan": ..., "actions": [tool calls]}`. Independent calls are issued together and run concurrently.
2. **Act** — tools query TigerGraph; compact results (≤ 9k chars each) go back to the LLM.
3. **Reflect** — the LLM either asks for more tools (e.g. it found the edition via `games_neighbors`, now it
   needs the event) or writes `{"final": {status, answer, explanation, citations}}`.
4. **Verify (zero tokens)** before accepting a final answer:
   * an answer with no TigerGraph step is rejected ("nothing is known until a tool returns it");
   * **grounding**: every multi-word name in the answer must occur in some tool result; an answer naming
     anyone the graph never returned is sent back once with the offending names (this stops the model
     "remembering" a real-world winner for an edition the corpus lacks);
   * citations are filtered to documents the tools actually returned;
   * **evidence-linked citations**: structured tools record which documents back each result row
     (a nation's medal events, an athlete's wins, one edition of an event). When the final answer names
     that row's nation / athlete / event / year, the row's documents are cited automatically. The model
     answers "JPN, 8 golds", and the 8 event articles behind those golds are cited without extra tokens.

The evidence policy lives in the system prompt (`r2/prompts.py`) and is general: corpus over world
knowledge; signed official decisions over scoreboards, schedules, feeds, media and blogs; **later
publication ≠ more authority** (a later blog repeating a superseded figure does not win); separate event
time, effective time and publication time; registrations ≠ starters, projections ≠ measurements, current
nationality ≠ entered NOC; "no record of X" ≠ "X did not happen"; `answered` / `partial` /
`not_in_corpus` defined by whether each requested fact is established.

## 4. Outputs and how they are checked

| File | Produced by |
|---|---|
| `answers_public.jsonl`, `answers_hidden.jsonl` | `run.sh` — one line per question: qid, status, answer, explanation, citations, input/output tokens, latency_ms, trace |
| `metrics.json` | `python -m r2.metrics` — computed **only** from the answer files (public accuracy via `r2/score.py`, method recorded in the file) |
| `logs/tigergraph_queries.jsonl` | `r2/tg.py` — every installed-query call: UTC timestamp, call_id, qid, query, endpoint, params, rows, ms |
| `outputs/graph_counts.json` | `build.sh` — vertex and edge counts by type, read back from TigerGraph |
| `<answers>.meta.json` | model, temperature, seed, reasoning effort, graph, prices, workers, wall clock for the run |
| `outputs/pipelines/` | `run_pipelines.sh` — RAG and GraphRAG answer files (same format, with traces) and `comparison.json` for all three pipelines; GraphRAG's TigerGraph calls are in `logs/pipelines/` |
| `outputs/vector_index.json` | `build.sh` — the ChromaDB index built for RAG (chunks, embedding model, dimensions) |
| `submission/` | `make_submission.sh` — copies of the deliverables above, verified with `r2.check`; `submission/pipelines/` holds the 3-pipeline comparison, the RAG and GraphRAG answer files, and GraphRAG's query log |
| `outputs/archive/`, `logs/archive/` | our earlier Groq submission (answers, metrics, query log), kept for comparison |

Each TigerGraph trace step carries the same `call_id` and `ts` as its query-log line.
`python -m r2.check` verifies: all fields present; trace tokens sum to the totals; LLM step times fit in
`latency_ms`; every TigerGraph step is in the log with matching timestamp/query/rows; `metrics.json` equals a
fresh recomputation.

## 5. Setup

* Python 3.12, `pip install -r requirements.lock` (exact versions; `build.sh` does this).
* `cp .env.example .env`, then fill in TigerGraph (Savanna host + secret, or Community Edition host/ports)
  and one LLM provider key. Any OpenAI-compatible endpoint works (`LLM_PROVIDER` =
  gemini | groq | openai | openrouter | anthropic | together | ollama | custom). The default, and the
  model of the submitted runs, is **`gemini-3.8-flash`** (`GEMINI_API_KEY`). Cost in `metrics.json` uses
  each preset's list price, or `PRICE_INPUT_PER_M` / `PRICE_OUTPUT_PER_M` when set. Gemini's billed thinking
  tokens are counted as output tokens.
  The project's `.env` overrides variables already set in the shell, so a stale `TG_HOST` from another
  project can't redirect a run.
  Optional: `LLM_FALLBACK_KEYS` (comma-separated keys for the **same** provider and model) is used in order
  when a key hits a per-day quota. `LLM_TOKENS_PER_MINUTE` paces calls under a per-minute limit.
  `RUN_WORKERS` (default 4) answers several questions in parallel, each worker with its own TigerGraph
  client; answers and traces are the same as a one-at-a-time run.
* RAG baseline: `build.sh` also builds the ChromaDB index (about 3 minutes, about $1 of embeddings).
  The index always embeds with `gemini-embedding-001` through `GEMINI_API_KEY`, whatever
  `LLM_PROVIDER` is (`EMBED_MODEL` / `EMBED_DIM` in `.env`). `SKIP_VECTOR_INDEX=1 ./build.sh corpus.jsonl`
  builds only the graph.
* Run safety:
  * `r2.run` checks TigerGraph with one installed query before it spends any LLM tokens.
  * If every TigerGraph call for a question fails (for example, the workspace is suspended), or every LLM
    key is out of quota, the run stops without saving that answer. Re-running the same command resumes at
    that question.
  * LLM timeouts and connection errors are retried. If an LLM call still fails, the question is asked
    again (up to 3 times). An infrastructure failure is never recorded as a `not_in_corpus` answer.
* Offline tests (no TigerGraph, no LLM): `R2_CORPUS=corpus.jsonl pytest tests/test_r2.py`.
  `tests/fake_tigergraph.py` is an in-memory emulation of the installed queries used **only** by tests and
  prompt development; `run.sh` always talks to TigerGraph.

## 6. Rules compliance

* TigerGraph is queried while answering: every answer's trace has TigerGraph steps, mirrored in the log.
* No question-specific rules: no regexes on question wording, no qids in code, no answers in code. Parsing
  rules target document formats; the prompt states a general evidence policy.
* Same model and settings for both runs; settings recorded in `*.meta.json` and `metrics.json`.

**Run notes (stated so nothing has to be discovered):**
- Both answer files come from one clean, uninterrupted run each of `./run.sh` on the tagged code and
  settings (`gemini-3.8-flash`, temperature 0, seed 7, 4 workers), with no retried or re-run
  questions. The query log holds exactly those two runs.
- The public set was also our development set: model choice and the general fixes were measured on it.
  Three full public runs on Gemini 3.8 Flash scored 97.4%, 97.2% and 97.7%; the submitted run, on the
  final code, scored 96.2%. That spread is the run-to-run variation of a hosted LLM, which is not
  bit-for-bit deterministic even at temperature 0. Statuses are stable: two earlier runs agreed on all
  50. The TigerGraph steps are deterministic.
- Our first submission used Groq `openai/gpt-oss-120b` on a free tier (92.5% public, citation recall
  81.5%). Its answers and query log are kept in `outputs/archive/groq_2026-11-28/` and
  `logs/archive/`.
- Rate-limit waits, if any, are recorded per LLM step (`rate_limit_wait_ms`). `metrics.json` reports
  latency both with and without them.

## Repository map

```
build.sh, run.sh           one-command build / run
r2/parse.py                corpus -> typed records (events, athletes, sources, films, offices, text index)
r2/build.py                schema install, bulk upsert, query install, graph counts
r2/tg.py                   TigerGraph client + query log
r2/tools.py                agent tools over installed queries
r2/agent.py                plan / act / reflect / verify loop and trace
r2/prompts.py              system prompt (evidence policy, tool catalogue)
r2/llm.py                  OpenAI-compatible client with token accounting and retries
r2/run.py                  question runner (resumable, parallel workers, run safety)
r2/metrics.py, score.py    metrics.json; public scorer incl. citation precision/recall
r2/check.py                pre-submission consistency check (fields, tokens, query log, metrics)
r2/demo.py, r2/static/     live demo UI
r2/baselines.py            RAG (ChromaDB) and non-agentic GraphRAG baselines; vector index build
r2/compare_pipelines.py    3-pipeline comparison -> outputs/pipelines/comparison.json
run_pipelines.sh           one-command 3-pipeline run on the public questions
gsql/schema.gsql, gsql/queries.gsql
make_submission.sh         gathers and verifies the deliverables in submission/
scripts/experiment.sh      dev: run the public set with another model, outside the submission files
scripts/compare.py         dev: compare answer files (accuracy, citations, tokens, latency, cost)
tests/                     offline tests + query emulation for tests
docs/architecture_r2.svg   the diagram above
```

Round 1 material is kept for reference and is not used by Round 2:
- `docs/round1/` holds the write-ups.
- The Round 1 system is in `src/`, `dashboard/` and `site/`, with its data in `data/`.
- Its results are in `outputs/results_*`, `outputs/summary_*` and `outputs/submission_hidden.*`.
- So are the other files in `scripts/`, apart from the two listed above.

# 10-minute judging script

**What you need open, in this order:**

1. `docs/architecture.svg` — full screen
2. `RESULTS.md` on GitHub
3. `src/agents/orchestrator.py`, scrolled to `_check_query_grounding`
4. `outputs/submission_hidden.jsonl`

Nothing else. Don't live-demo unless they ask — a cold TigerGraph workspace or
a slow first query will eat two minutes you can't get back. If they do ask,
the page is `/dashboard/live.html` and the question to type is in §6.

Timings are a guide. **If you're running long, cut §5, not §2.**

---

## 0 · Open cold (0:00–0:40)

> "I want to start with a query my system produced, because the whole project
> is a reaction to it.
>
> The question was: *which athletics event at the 2008 Summer Olympics had the
> highest number of competitors?*
>
> It compiled to an aggregation over athletics, at that edition. That query is
> **valid**. It runs. It filters on a real discipline and a real Games — both
> of which the question actually names. It returns 43 rows from TigerGraph,
> every one a real document with a citable ID.
>
> And the answer it gave was **43**.
>
> It counted the events instead of ranking them. The right answer is *Men's
> marathon*.
>
> Every structural check passes. Valid syntax, real filters, non-empty result,
> real citations. If you only saw the answer and the sources, you could not
> tell. **43 is a perfectly plausible number.**"

*Pause here. Let it sit for a beat.*

---

## 1 · The thesis (0:40–1:30)

> "That's the failure mode that makes GraphRAG riskier than plain RAG.
>
> When RAG fails it usually fails *visibly* — it says I don't know, or it
> quotes a passage that obviously doesn't answer you. When a graph query is
> **subtly wrong**, it fails invisibly, and it hands you a number with
> footnotes attached.
>
> So the question I built this project around isn't *can we query a graph*.
> It's: **how do you check that a compiled query answers the question that was
> actually asked?**
>
> That check is the system. Everything else is plumbing around it."

---

## 2 · The architecture — ⚠ your core slot (1:30–4:00)

**Open `docs/architecture.svg`. Work top to bottom. Don't read the boxes aloud
— point and narrate.**

**Ingestion (top band) — 15 seconds.**
> "Offline, zero LLM calls. A deterministic regex parser over Wikipedia
> infoboxes — 2,951 documents, 2,187 with structured event data. I didn't use
> an LLM to extract, because an LLM that hallucinates a competitor count
> poisons everything downstream. The parse is exact and free."

**TigerGraph (middle band) — 45 seconds. Slow down here, it's their product.**
> "Two layers in one graph. A **structured layer** — OlympicEvent,
> GamesEdition, Discipline, with IN_GAMES and GAMES_SEQUENCE edges. And a
> **vector layer** — 9,065 chunks with 768-dimension embeddings stored on the
> Chunk vertices.
>
> One edge does disproportionate work: **GAMES_SEQUENCE**. The question *who
> won gold at the Summer Olympics immediately before 2016* — that fact is in
> **no single document**. It's a property of the chronology. Walking that edge
> resolves it exactly, and it skips Winter editions rather than counting them.
> No amount of top-k retrieval gets you there. That's the case where a graph
> isn't a nicer index — it's the only thing that works.
>
> Six installed GSQL queries do the retrieval. All the counting, the argmax,
> the chronology walks happen **in the graph**, not in the model."

**Three pipelines (lower band) — 30 seconds.**
> "Same graph, same embedder, and — this matters — **the same model for all
> three**. An earlier version let the graph pipelines use a deterministic regex
> compiler while RAG spent tokens on an LLM. That made my agent look brilliant
> and measured nothing. If one arm gets a free oracle you're not comparing
> strategies, you're comparing who got the oracle."

**The loop (bottom band) — 50 seconds. This is the money.**
> "Triage, then **verify**, then repair, then answer.
>
> Verify is the gate. Before trusting any compiled query I check it against the
> question with five deterministic rules — zero tokens:
>
> - every **string** it filters on must appear in the question
> - every **number** too
> - all stated **constraints** must be consumed
> - the spec must be the **shape** it claims
> - and the **answer type** must match what was asked — that's the one the
>   marathon query failed
>
> And here's the part I think is the actual contribution: when verification
> fails, the diagnostic doesn't just say *bad query*. It names **which slot is
> wrong**. Which means most failures get repaired by a **rule**, not by a
> reasoning loop. The agent only escalates to LLM planning when deterministic
> repair genuinely can't help."

---

## 3 · One concrete repair (4:00–5:00)

*Pick ONE. The venue/date one lands best.*

> "Concretely. *Who won gold in the event held at Richmond Olympic Oval on 14
> February 2010?*
>
> That names its event by **where and when**, not by title. No event page is
> *called* that — so a title query matches nothing, and the agent would burn
> its whole step budget rephrasing before answering from whatever text was
> lying around. It said **Shani Davis**. The answer is **Martina Sáblíková**.
>
> But a venue+date query takes exactly those two filters. So the repair lifts
> the venue and the date straight out of the question text and re-issues it.
> Nothing invented — the strings were already there.
>
> That single rule moved multi-hop questions from **1 of 9 to 27 of 28.**"

---

## 4 · Results (5:00–6:30)

**Switch to `RESULTS.md` on GitHub.**

> "100 questions. Same model, temperature 0, live TigerGraph.
>
> RAG **0.20**. Fixed GraphRAG **0.37**. Agentic GraphRAG **0.96**.
>
> But the number I'd point at is this one —" *(point at tokens)*
>
> "**the agent uses fewer tokens than plain RAG.** 1,437 a query against
> 2,763. Cost per *correct answer* is 1,497 versus 13,817 — **nine times
> cheaper**.
>
> That inverts the usual assumption that agentic means expensive. It's cheaper
> because verification and repair are deterministic — 16 of those 100
> questions resolved with **zero reasoning tokens**. Meanwhile RAG pays full
> context on every question including the 30 it then declines to answer.
>
> And this file is generated, never hand-written. `make_report` reads the
> benchmark JSON. If a number here is wrong, the run was wrong."

**If they ask "is this tuned to the test set" — answer before they ask it:**

> "I should say plainly: the repair rules came from reading failures on this
> set. They're general rules — they read the question and the graph, never a
> gold answer — but this is a development benchmark and I won't call it
> held-out. The honest held-out evidence is the hidden 50, which has no gold
> answers. Re-running it after the fixes changed **30 of 50 answers.**"

---

## 5 · What doesn't work — cut this first if short (6:30–7:15)

> "Two question families score **zero**, and they're in the report, not hidden.
>
> *Among all events held at X, which had the most competitors* — that's a
> superlative scoped by **venue**, and my superlative query type takes a
> discipline and an edition. The question isn't expressible, so the agent
> answers from the wrong scope.
>
> The other needs host-city → Games resolution, which isn't in the schema.
>
> Both are **schema gaps, not reasoning failures**, and both are a day's work
> to close. I'd rather tell you exactly why I fail than show you a round
> number."

---

## 6 · Close (7:15–8:00)

> "The thing I didn't expect: **three of the worst bugs I found were in my
> benchmark harness, not the system.**
>
> The report generator had its run names hardcoded to an older sweep and
> silently skipped missing files — so it was rendering three different
> configurations side by side as one result. The submission exporter only ever
> *read* a results file, so the artifact I nearly shipped predated every fix.
> And errored rows were dropped from the denominator, turning 0.483 into 0.500.
>
> A system that confidently tells you wrong things is the problem I set out to
> solve. It turned out my grader could do it too — and that's much easier to
> miss, because nobody grades your grader.
>
> All three now fail loudly. A missing run is an error. Sections that disagree
> about the model are an error. Errored questions count against the pipeline
> that errored.
>
> That's the system: **verify the query, repair it deterministically, and
> escalate only when you must.**"

**Leave 2 minutes for questions.**

---

## Likely questions — short answers

**"Why not just use a bigger model?"**
> A bigger model writes better queries, but it has no way to *know* its query
> was wrong. Verification is a different axis from capability. Everything here
> runs on Llama 3 8B locally — the gains come from checking, not from scale.

**"Isn't this just prompt engineering?"**
> The opposite. I have a prompt rule telling the compiler how to pick a query
> type. It helped — and then it broke every lookup question, because I'd
> over-generalised "how many". The verifier caught it. A prompt is a request;
> a verifier is a check. That's why the rules exist in code.

**"How does this generalise beyond Olympics data?"**
> Four of the five rules are domain-free — they compare a compiled query
> against the question string and the spec's own type. Only the title-pattern
> extraction knows about this corpus. Port it by swapping the schema and the
> spec vocabulary.

**"Why 0.96 rather than 1.00?"**
> Four questions. One is a genuine tie the executor flags as ambiguous and
> refuses to guess on, which I'd call correct behaviour. The rest are
> compile failures the repairs don't cover.

**"Why TigerGraph specifically?"**
> GAMES_SEQUENCE and the in-graph aggregation. Counting and argmax run as GSQL
> over the edge structure rather than in the model — exact, and free of token
> cost. The accumulator model made the chronology walk natural to express.

**"What would you do next?"**
> Close the two schema gaps — venue-scoped superlatives and host-city
> resolution. Then native `vectorSearch()`; embeddings are vertex attributes
> with client-side cosine today, which works but leaves TigerGraph's own vector
> index on the table.

---

## Delivery notes

- **The opener is the whole pitch.** If you land the 43, everything after it
  has a reason to exist. Rehearse that 40 seconds until it's automatic.
- **Say the numbers slowly.** 0.20, 0.37, 0.96 — pause between them.
- **Don't apologise for the two zeros.** Deliver them as evidence you measured
  honestly. Judges have seen plenty of demos that only show the happy path.
- **If a demo breaks, don't debug it.** Say "the recorded run is in RESULTS.md"
  and move on. Debugging live costs you the room.
- Check before you walk in: TigerGraph workspace **Active** (Savanna idles it
  out), and `/api/health` reporting `tigergraph` — **not `mock`**.

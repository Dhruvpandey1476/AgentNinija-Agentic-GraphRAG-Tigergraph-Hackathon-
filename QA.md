# Judging Q&A

Grouped by what the question is really probing. Short answers — say the first
sentence, stop, and expand only if they follow up.

Numbers quoted here are from `summary_v2_provided.json` (100 questions,
temperature 0, live TigerGraph) unless stated.

---

## A · Methodology — the ones that decide whether they believe you

**"How do you score correctness? Exact string match?"**
> Yes, strict. Normalize both sides — lowercase, strip punctuation and
> whitespace — then require equality against any accepted gold answer. No LLM
> judge in the published numbers. An LLM-as-judge exists behind a `--judge`
> flag but I didn't use it, because a grader that can be argued into a point is
> exactly the thing I'm complaining about elsewhere in this project.

**"Strict match must undercount — doesn't that penalise RAG unfairly?"**
> It penalises all three identically, and RAG most, yes. But RAG's losses
> aren't near-misses: it fails on aggregation and temporal questions because no
> top-k window holds the twelve documents you'd need to count across. Those are
> wrong, not loosely phrased. The place strict matching genuinely bites is
> multi-name answers like a doubles pair — that's the same rule for everybody.

**"Did you tune on the test set?"**
> Partly, and I'll be specific. The repair rules came from reading failures on
> the provided 100. They're general — each reads only the question string and
> the graph, never a gold answer — but that set is a development benchmark and
> I won't present it as held-out. The honest held-out evidence is the hidden
> 50: no gold answers at all, and re-running it after the fixes changed 30 of
> 50 answers.

**"So what's your real generalisation number?"**
> I can't give you an accuracy on the hidden set because it ships no gold
> answers. What I can show is that the same deterministic repairs fire there at
> similar rates — `replan_structural` on 16 of 50, `repair_literal` on 12 — and
> that the answers they produce are checkably better. The 2004 tennis question
> went from Serena Williams, who won no gold that year, to the actual pair.

**"Is the comparison fair? Same model everywhere?"**
> Llama 3 8B, temperature 0, same prompts, same graph, same embedder, all
> three. An earlier version let the graph pipelines use a deterministic regex
> compiler while RAG spent LLM tokens — that flattered my agent and measured
> nothing, so I threw those numbers away. If one arm gets a free oracle you're
> comparing oracles, not strategies.

**"Why Llama 3 8B rather than something strong?"**
> Because the claim is about verification, not capability. A weak compiler
> makes mistakes often enough to measure, which is the point — if I used a
> frontier model the error rate would drop and you couldn't see whether the
> checking layer does anything. It also runs locally, so every number here is
> reproducible without an API key.

---

## B · The system

**"What are the five verification rules, concretely?"**
> Literal grounding — every string the query filters on must appear in the
> question. Numeric grounding — same for numbers. Constraint coverage — if the
> question names two years and the query used one, it answers half the
> question. Shape validity — the spec must carry only keys its own type reads,
> or constraints get silently dropped. Answer-shape — a "which event" question
> can't be served by a query type that returns a count.

**"Give me a case where literal grounding earns its keep."**
> *"In the discipline that held the most events at the 2004 Summer Olympics,
> how many had more than 41 competitors?"* The compiler emits
> `discipline="Athletics"`. That word is nowhere in the question — it guessed.
> And because the diagnostic names the invented slot, the system resolves it
> from the graph with an argmax over per-discipline event counts, rather than
> reasoning about it.

**"How is this different from retry-on-failure, or self-consistency?"**
> Retry needs a failure signal. These queries don't fail — they return rows and
> citations. Self-consistency samples the same flawed compiler repeatedly and
> can agree on the same wrong query. The check here is external to the model:
> it compares the compiled query against the question text and the spec's own
> type definition. No sampling, no second opinion, no tokens.

**"Isn't this just prompt engineering with extra steps?"**
> The opposite, and I have the scar. I added a prompt rule telling the compiler
> how to choose between query types. It fixed superlatives and silently broke
> **every** lookup question — I'd over-generalised "how many". The verifier
> caught it. A prompt is a request; a verifier is a check. That's precisely why
> the rules live in code.

**"How many of the repairs are LLM-free?"**
> All of them. Repair is deterministic by construction — if it needed the model
> it would be replanning, which is the escalation path. 16 of 100 questions
> never touched the LLM for reasoning at all; they compiled, verified clean,
> and answered.

**"What happens when verification is wrong — false positives?"**
> I measured that. I replayed all 289 compiled specs from a prior run through
> the rules and checked whether any rejection hit a spec that had produced the
> correct answer. Zero. When a rule fires and repair can't fix it, the question
> escalates to the LLM loop — so a false rejection costs tokens, not accuracy.

**"Why not just have the LLM check its own query?"**
> Tried implicitly — that's what escalation does, and it's strictly worse per
> token. The failure is subtle enough that the model that wrote the query is
> the worst candidate to audit it. The rules cost nothing and don't share the
> compiler's blind spots.

---

## C · TigerGraph specifics

**"Why a graph database at all? Postgres would do this."**
> For most of these questions, yes — honestly. The one it wouldn't is
> `GAMES_SEQUENCE`. *"The Summer Olympics immediately before 2016"* is not
> stated in any document; it's a property of the chronology, and it has to skip
> Winter editions rather than count them. In SQL that's a recursive CTE you
> maintain by hand. As an edge walk it's the natural expression, and the
> accumulator model made it straightforward.

**"What did you actually build in TigerGraph?"**
> Two layers in one graph. Structured — OlympicEvent, GamesEdition, Discipline,
> with IN_GAMES, IN_DISCIPLINE, GAMES_SEQUENCE. Vector — 2,951 Documents and
> 9,065 Chunks carrying 768-dim embeddings. Six installed GSQL queries do all
> retrieval, and the counting and argmax happen in-graph rather than in the
> model.

**"Are you using TigerGraph's vector search?"**
> No, and I'd call that unfinished work. Embeddings are stored as a
> `LIST<DOUBLE>` attribute on Chunk and cosine runs client-side over a cached
> copy. Savanna 4.2.5 has a native `vectorSearch()` — I probed it, and the
> failure told me the attribute isn't declared as an embedding index, which is
> a schema change I didn't make in time.

**"Any friction with TigerGraph?"**
> Three real ones. GSQL `LIKE` is plain substring containment, so
> `'%men's 20 kilometres walk%'` matches the *women's* event — I fixed it by
> padding both sides with spaces so LIKE behaves as word-boundary matching.
> GSQL rejects method calls on `LIST` parameters, which killed a server-side
> vector query. And `getVertices` has no offset, so pulling 9,065 chunks in one
> response dropped mid-transfer — I partition by `chunk_index` and cache to
> disk, which took it from 890 seconds to 67.

---

## D · Results

**"Why 0.96 and not 1.00?"**
> Four questions. One is a genuine tie the executor flags as ambiguous and
> refuses to guess on — I'd call that correct behaviour, not a miss. The others
> are compile failures the repair rules don't cover.

**"Agentic uses fewer tokens than RAG — is that a typo?"**
> No, and it's my favourite result. 1,437 a query against RAG's 2,763. RAG pays
> full stuffed context on every single question, including the 30 it then
> declines to answer. The agent mostly runs a graph query and a free check.
> Per correct answer it's 1,497 against 13,817 — nine times cheaper.

**"Your latency is ~11s. Isn't the agent slower?"**
> On the mean, it ties RAG. But look at the median: 4.9s against RAG's 11.1s.
> RAG's mean and median are identical because every question costs the same.
> The agent is fastest on a typical question and slow on the minority needing
> several repair cycles. That's local Llama 3 on a laptop — a hosted model
> moves all three.

**"The production config shows 1.00. Why aren't you leading with that?"**
> Because it isn't a like-for-like comparison. That run enables a regex fast
> path that bypasses the LLM compiler entirely — GraphRAG spends literally zero
> tokens. It's a useful ceiling for a deployment, but quoting it against RAG
> would be dishonest, so I lead with the controlled run.

**"The chained set is only 0.48. Isn't that weak?"**
> It's adversarial by design — I generated it specifically to break the system,
> with questions whose subject must be resolved before it can be queried. RAG
> gets 0.067 and fixed GraphRAG 0.183 on the same set. The ranking is what
> matters there, and two families score zero for reasons I can name exactly.

**"Walk me through a failure you haven't fixed."**
> *"Among all events held at Olympic Weightlifting Gymnasium, which had the
> most competitors?"* That's a superlative scoped by **venue**, and my
> superlative query type takes a discipline and an edition. The question isn't
> expressible, so the agent answers from the wrong scope and returns the 1996
> event instead of the 1988 one. It's a schema gap — one field on one spec
> type — not a reasoning failure.

---

## E · Hostile / sharp

**"This looks like a lot of hand-written rules. Is that AI?"**
> The rules are the contribution. The interesting claim isn't that an LLM can
> plan; it's that a cheap deterministic check catches a failure class that
> scale doesn't fix, because a bigger model has no way to *know* its valid
> query answered a different question. The LLM still does what it's good at —
> turning English into a query. I just stopped trusting it unconditionally.

**"How do I know the benchmark isn't broken?"**
> You partly don't, and I'd rather say so — three of the worst bugs I found
> were in the harness, not the system. The report generator silently mixed
> three configurations into one table. The submission exporter never re-ran the
> hidden set. Errored rows were dropped from the denominator, inflating 0.483
> to 0.500. All three now fail loudly, `RESULTS.md` is generated rather than
> written, and there are 47 tests.

**"Could you have gotten 0.96 by just writing better prompts?"**
> I don't think so, and the lookup regression is my evidence: a prompt rule
> that was correct for one question type silently destroyed another, and
> nothing in the prompt layer could have told me. But I can't prove a negative
> — what I can show is that 43 of 100 questions needed `replan_structural`, a
> structural rewrite no prompt produces.

**"What's the weakest part of this project?"**
> That the repair rules were written against failures I'd already seen. They
> generalise by construction — they read the question and the graph, not
> answers — but I'd want a second, untouched corpus before claiming they
> transfer. After that, the two schema gaps, and not using native vector
> search.

---

## Four things to say even if nobody asks

1. **The tuning caveat.** Volunteer it. It costs nothing and buys every other
   number credibility.
2. **The token result.** Cheaper *and* more accurate is the surprising part;
   0.96 alone is just a big number.
3. **The two zeros.** Naming your failures precisely reads as rigour.
4. **The harness bugs.** "Nobody grades your grader" is the most memorable line
   you have, and it's true.

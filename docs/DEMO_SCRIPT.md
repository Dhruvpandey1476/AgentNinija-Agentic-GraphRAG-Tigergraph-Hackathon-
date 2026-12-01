# Live judging script (≈ 8 minutes + Q&A)

Fill the **[brackets]** from your final `metrics.json` before the call. Never say a number you can't show
in a file: judges recompute everything.

**Before the call (10 min earlier)**
1. Savanna workspace **Active**. Run `python -m r2.run --ask "Who won the men's 100 metres at the 2028 Summer Olympics?"` once to warm the connection.
2. Open these windows:
   * `docs/architecture_r2.svg` in a browser
   * a terminal in the repo
   * `python -m r2.demo`, then http://localhost:8028
   * `answers_hidden.jsonl` in the editor
3. Rehearse the four "unseen" questions in section 3 and check the answers match the notes. If one is off, swap it for another, and never demo an answer you haven't seen.

---

## 1. Opening (30 s)

> "Round 1 asked one-field questions. Round 2 asks something harder: what is *actually established* when
> documents disagree, change over time, or are silent.
>
> Our system is an agent that plans its own TigerGraph queries, weighs sources by who published them and
> when they took effect, and treats 'not in the corpus' as a correct answer, not a failure.
> Every answer comes with citations, a step-by-step trace, and a matching TigerGraph query log."

## 2. Architecture (2 min) · show `docs/architecture_r2.svg`

**Left: build.**
> "`build.sh` turns 3,530 documents into a typed graph with **no LLM at all**. Parsing takes about 10
> seconds and gives the same graph every time. The rules are about document *formats*, not questions:
> Olympic event infoboxes become Event, Athlete, Noc and EventSeries vertices. Films and politicians
> become their own vertices. The 39 LA 2028 source records become SourceRecord vertices that carry the
> publisher, the publication time in UTC, and an authority level from 5, a signed jury decision, down
> to 1, a fan post."

**Middle: TigerGraph.**
> "That's 126 thousand vertices and 1.15 million edges. Even full-text search lives *inside*
> TigerGraph: a BM25 index of 111 thousand Token vertices, with no separate vector database.
> The agent calls 15 installed GSQL queries.
> The one I like most is `event_dossier`. It returns every source record that names an event, and also
> every record that only names one of the event's *athletes*: two hops, Event to Athlete to
> SourceRecord. That's how a transfer notice that never mentions the omnium still turns up when you ask
> about the omnium."

**Right: the agent.**
> "The LLM plans, calls tools in parallel, and reflects. Before any answer is accepted, three checks run
> with zero tokens:
> - Did it actually query the graph?
> - Does every name in the answer appear in something the graph returned?
> - Are the citations real documents it saw?
>
> The name check exists because in testing the model once 'remembered' a 2008 judo champion the
> corpus doesn't contain. The check caught it, and the agent corrected itself to `partial`, with 2008
> reported missing. That's the right answer."

**Bottom: evidence policy.**
> "One general policy, no question-specific rules:
> - Signed decisions beat scoreboards, schedules, media and blogs.
> - **Later publication is not more authority.**
> - Event time, effective time and publication time are kept apart.
> - Registered isn't started, and projected isn't measured.
> - 'No record' doesn't mean 'didn't happen'."

## 3. Live demo (4 min) · http://localhost:8028

Point at the trace each time: purple = LLM call with tokens, teal = TigerGraph query with rows and ms,
green = verification.

**A. Sources that disagree (public question 41; judges know the answer)**
> "A blog published on July 24 lists Bouchardy third. Does that supersede the athletics jury's result? Explain."

Expect: **No.** The blog republishes the provisional 21:07 scoreboard. The signed photo-finish jury
decision, effective 22:15 PDT on 23 July, confirmed Sipho Asante-Mensah third.
> "Notice the blog is the *newest* document, and the system still doesn't trust it."

**B. Honesty**
> "Who won the women's 4 × 100 metres relay at the 2028 Summer Olympics?"

Expect: `not_in_corpus`.
> "There *is* a 2028 women's 100 metres, and a naive matcher would return its winner. Our event resolver
> treats numbers and gender as hard constraints, so '4 × 100 relay' can't match '100 metres'."

**C. Graph reasoning (aggregation + traversal)**
> "Which athletes won three or more gold medals at the 2028 Summer Olympics?"

Expect: one `top_athletes` query listing Elin Kjellberg (4), Min-jae Gil, Xinyi Gu and Iker Cifuentes
(3 each), counted in GSQL rather than by the LLM.

**D. Unseen questions (rehearse first; none are in the question sets)**

| Ask | What a good answer says |
|---|---|
| "When did the LA 2028 men's singles table tennis evening match on table 1 actually start?" | 18:32 PDT on 15 July (signed clock log). The feed's "16 July 01:30 UTC" is the **same moment** in UTC, and the fan blog that called it "pushed back a day" misread the time zone. |
| "When was the LA 2028 men's triathlon final held?" | 30 July, 09:00 PDT, moved from 29 July 19:00 by the binding heat bulletin. The ticket email sent *after* the bulletin still shows the old time. |
| "Are the two Tursunov archers at LA 2028 siblings?" | Can't be established. The registry records no family relationship, and the delegation declined to comment. The fan post is speculation. |
| "Did Marek Wróblewski keep his LA 2028 men's sabre bronze?" | Yes. The fencing jury's certified register says both bronzes are final. The aggregator's claim comes from a legacy feed that carries one athlete per medal colour. |

If the judges give their own questions, take them straight away. Read the trace aloud: which tools it
picked and why.

## 4. Reproducibility and efficiency (1 min)

> "Everything you just saw is reproducible:
> - `./build.sh corpus.jsonl` and two `./run.sh` commands, with locked dependencies.
> - Every TigerGraph step in a trace has a `call_id` and timestamp that match a line in our query log.
> - `python -m r2.check` verifies that trace tokens add up, that each TigerGraph step is in the log, and
>   that `metrics.json` matches a recomputation from the answer files."

Run `python -m r2.check answers_public.jsonl answers_hidden.jsonl` live: it prints **OK**.

> "Cost: about **8,700** tokens per question including the model's thinking, a median latency of
> **about 13 seconds**, and **78 cents** for all 100 questions on Gemini 3.8 Flash. The graph does the
> counting, sorting and joining, so the LLM mostly decides what to ask and how to say it.
> On the public set we measure **96.2%**, scored fact by fact, and our citations recover **97.6%** of the
> published supporting documents. The method is written into `metrics.json`."

If asked why Gemini 3.8 Flash: we measured three models on the same public questions.
- Gemini 4 Argon matched its accuracy at 6× the cost and 3× the latency.
- Flash-Lite was faster but missed conflicting-source questions.
- Four full public runs scored between 96.2% and 97.7%; two of them had identical statuses on all 50.

**Reproduce a hidden answer on request:**
`python -m r2.run questions_hidden.jsonl /tmp/repro.jsonl --only r2-0XX --fresh`, then compare it with
that line in `answers_hidden.jsonl`. The graph steps are deterministic. The LLM runs at temperature 0
with a fixed seed, but hosted models can still vary their wording slightly. Say that up front rather
than let them discover it.

## 5. Close (20 s)

> "Three things to remember:
> - The corpus turns into a graph without an LLM, so it's exact and repeatable.
> - TigerGraph does real work at answer time: multi-hop evidence, counting, and BM25 inside the graph.
> - The agent knows the difference between *newer* and *more authoritative*, and between *unknown* and
>   *false*.
>
> Thank you."

---

## Likely judge questions

**"Isn't the authority ranking a hand-written rule?"**
It's a general rule about *publishers* ("signed", "jury", "blog", "fan"), read from the `Source:` line,
and it never looks at questions. It's only a hint: the prompt tells the agent to read the content, and a
signed record can still be superseded by a later signed record. Examples: the venue v1.0 assignment
replacing draft v0.7, and the binding heat bulletin replacing the published schedule.

**"Did you tune it on the public questions?"**
We used them as a development set, as intended. There are no question regexes, qids or answers in the
code; parsing rules target document formats. The hard-constraint event matcher and the grounding check
are general fixes for failure *classes* we saw.

**"Why not embeddings / a vector DB?"**
BM25 inside TigerGraph is deterministic, needs no embedding model or extra service, and costs zero
tokens. Most questions are answered from structured vertices anyway; full text is for "why" questions
and records referred to by date or claim.

**"What happens when the corpus doesn't have it?"**
The event resolver returns nothing instead of a nearest neighbour, the trace shows the empty query, and
the status is `not_in_corpus`. For a list of years we answer `partial` and name the missing ones.

**"How do you know the TigerGraph calls in the trace really happened?"**
Every TigerGraph step's `call_id` and timestamp match `logs/tigergraph_queries.jsonl`, and
`r2.check` verifies that for every answer.

**"What are the weaknesses?"**
- Team medal strings in the source infoboxes have no separators, so team medals are found by matching a
  name inside the string rather than through athlete edges.
- Hosted LLMs at temperature 0 can still vary slightly between runs (wording, not status: two full
  public runs gave identical statuses for all 50 questions).
- Latency is about 15 s per question, mostly the model's thinking. A faster model (Flash-Lite, ~5 s)
  cost us accuracy on conflicting-source questions, so we chose accuracy.
- The authority hint is a heuristic: it guides the model, it doesn't decide.

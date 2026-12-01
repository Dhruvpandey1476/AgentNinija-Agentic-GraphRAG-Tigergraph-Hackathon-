# Live judging script (≈ 10 minutes + Q&A)

Every number below comes from a file you can open during the call (`metrics.json`, `outputs/graph_counts.json`,
`answers_*.jsonl`). Never say a number you can't show; judges recompute everything.

**What you're scored on in this call:** live judging (architecture + demo) is 15%, and repeatability
(live reproduction) is another 15%. The script covers both.

---

## Before the call (15 minutes earlier)

1. **TigerGraph:** at tgcloud.io → Workspaces, make sure the workspace shows **Active**. Resume it if not.
   It auto-suspends when idle.
2. **Terminal 1** (in the repo):
   ```
   python -m r2.run --ask "Which nation won the most wrestling gold medals at the 2024 Summer Olympics?"
   ```
   This warms up TigerGraph and the LLM. Expect `JPN, 8` with 8 citations.
3. **Terminal 2:** `python -m r2.demo`, then open **http://localhost:8028**. The top bar must show a green
   **TigerGraph online** dot, **126,202 vertices · 1,152,586 edges**, and **LLM gemini-3.8-flash**.
4. **Browser tabs, in this order:**
   1. `docs/architecture_r2.svg`
   2. the demo page
   3. the GitHub repo (README results table)
5. **Editor:** `answers_hidden.jsonl` and `metrics.json` open.
6. **Close everything else.** Silence notifications. Use browser zoom 110–125% so judges can read.

---

## 1. Opening hook (30 s)

> "Round 1 asked one-field questions. Round 2 asks something harder: **what is actually established when
> documents disagree, change over time, or say nothing at all?**
>
> We built an agent that plans its own TigerGraph queries, weighs sources by **who published them and
> when they took effect**, and treats *'not in the corpus'* as a correct answer, not a failure.
>
> On the public set it scores **96 to 98 percent** across four full runs, its citations recover **97.6
> percent** of the published supporting documents, and everything you'll see is reproducible from the
> repo."

## 2. The problem, and our answer to each challenge (45 s)

Say it as a list. Judges remember lists.

> "The brief names five challenges. Here is how each one is handled:"

| Challenge | Our mechanism |
|---|---|
| **Incomplete information** | The event resolver returns *nothing* rather than the nearest event, so the status becomes `not_in_corpus` or `partial`, with the missing parts named. |
| **Conflicting information** | Every LA 2028 source record is a graph vertex with its publisher and an authority level, from 5 (signed jury decision) down to 1 (fan post). |
| **Temporal changes** | Publication time is stored in UTC. The prompt separates *event time*, *effective time* and *publication time*. |
| **Source reliability** | Signed official decisions beat scoreboards, feeds, media and blogs, and **newer is not more authoritative**. |
| **Combined reasoning** | `event_dossier` gathers the event article plus every record about it **or about its athletes**, in time order, in one query. |

## 3. Architecture (2.5 min) · tab: `architecture_r2.svg`

**Left: build (no LLM at all).**
> "`build.sh` turns 3,530 documents into a typed graph **without any LLM**. Parsing is deterministic and
> takes about ten seconds, so the graph is identical every time and costs zero tokens.
> - Olympic infoboxes become Event, Athlete, Noc, Games and EventSeries vertices.
> - Films and politicians get their own types, with office terms linked to predecessors and successors.
> - The 39 LA 2028 source records become SourceRecord vertices carrying publisher, UTC time and authority."

**Middle: TigerGraph does the work.**
> "That's **126 thousand vertices and 1.15 million edges**, over 12 vertex types and 16 edge types.
> - Even full-text search lives *inside TigerGraph*: a BM25 index of **111 thousand Token vertices**, with
>   no vector database and no embedding model.
> - The agent calls **15 installed GSQL queries**. Counting, grouping and sorting happen in GSQL, not in the
>   LLM's head.
> - My favourite is `event_dossier`, a two-hop query from Event to Athlete to SourceRecord. A transfer
>   notice that never mentions the omnium still turns up when you ask about the omnium, because it names
>   one of its athletes."

**Right: the agent loop.**
> "The LLM, Gemini 3.8 Flash at temperature 0, **plans**, calls tools **in parallel**, **reflects**, and
> answers. Usually that's two LLM calls and three or four TigerGraph queries.
>
> Before an answer is accepted, checks run that cost **zero tokens**:
> 1. Did it actually query the graph?
> 2. **Grounding:** does every name in the answer appear in something TigerGraph returned? In testing the
>    model once 'remembered' a real 2008 judo champion the corpus doesn't contain. This check caught it,
>    and the agent corrected itself to *partial, 2008 missing*.
> 3. Citations are only documents the graph actually returned.
> 4. **Evidence-linked citations:** when the answer names a nation, athlete or event from a result row,
>    the documents behind that row are cited automatically. That took our citation recall from 81 to 98
>    percent."

**Bottom: evidence policy.**
> "One general policy, and no rule mentions any question:
> - signed decisions beat scoreboards, schedules, media and blogs;
> - **later publication is not more authority**;
> - registered is not started, and projected is not measured;
> - 'no record' doesn't mean 'didn't happen'."

## 4. Live demo (4 min) · tab: demo page

Point at the screen as you talk.
- The **answer card** is green for answered, amber for partial, grey for not in corpus.
- The **cost panel** shows tokens, latency, LLM calls and TigerGraph queries.
- The **checks panel** shows the three ✓ marks.
- In the **trace**, purple steps are LLM calls, teal steps are TigerGraph queries with rows and
  milliseconds, and green steps are checks.

Each question takes about **10–25 seconds**. Fill the wait by reading the trace aloud as it appears.

**A. Sources that disagree** · chip *Conflicting sources* (public 041)
> "A blog published on July 24 lists Bouchardy third. Does that supersede the athletics jury's result?"

Expect: **No.** The signed photo-finish jury result, at **22:15 PDT on 23 July 2028**, confirms
Ondřej Bondarchuk, Haoran Jing, then **Sipho Asante-Mensah** third, with Bouchardy fourth.
> "Notice the blog is the **newest** document, and the system still doesn't trust it. Newer isn't more
> authoritative."

**Click a citation chip.** The source document slides in, read live from TigerGraph, with the question's
words highlighted.
> "Every claim is one click from its source."

**B. Facts that changed over time** · chip *Changed over time* (public 042)

Expect: originally **Long Beach Arena**, actually **Carson Velodrome**.
> "A draft venue plan, a signed assignment, and a directory that still repeats the draft. It takes the
> signed assignment."

**C. Honesty** · chip *Not in corpus* (public 028)
> "Who won the women's 4 × 100 metres relay at LA 2028?"

Expect: grey **Not in corpus**.
> "There *is* a 2028 women's 100 metres, and a naive matcher would return its winner. Our resolver treats
> numbers and gender as hard constraints, so '4 × 100 relay' can never match '100 metres'. An invented
> answer scores zero. An honest 'not in corpus' scores."

**D. Partly answerable** · chip *Partly answerable* (public 029)

Expect: amber **Partly answered**. 2004 Keiji Suzuki; 2012 and 2016 Teddy Riner; **2008 listed as not
in the corpus**.
> "It answers what the corpus supports and names exactly what's missing."

**E. The graph doing the work** · chip *Graph aggregation*
> "Which athletes won three or more gold medals at LA 2028?"

Expect: **Elin Kjellberg (4)**, then Iker Cifuentes, Min-jae Gil and Xinyi Gu (3 each). Point at the trace:
> "**One** `top_athletes` GSQL query did the counting. The LLM never counted anything, and every event
> document behind those medals is cited."

**F. The judges' own questions.** Invite them:
> "Please give us anything you like."

Type the question exactly as they say it, then read the trace aloud. If you need a fallback, these
are **in neither question set** and were checked on the final system:

| Ask | Good answer |
|---|---|
| "When did the LA 2028 men's singles table tennis evening match on table 1 actually start?" | **18:32 PDT, 15 July 2028** (signed clock log). A feed's "16 July 01:30 UTC" is the *same moment*; a fan blog that said "pushed back a day" misread the time zone. |
| "When was the LA 2028 men's triathlon final held?" | **30 July 2028, 09:00 PDT**, moved by the binding heat bulletin. A ticket email sent later still shows the old time. |
| "Are the two Tursunov archers at LA 2028 siblings?" | **Not in corpus.** The registry records no relationship and the delegation declined to comment; the fan post is speculation. |
| "Did Marek Wróblewski keep his LA 2028 men's sabre bronze?" | **Yes.** The fencing jury's certified register says both bronzes are final; the aggregator's later claim is wrong. |

## 5. Reproducibility (1 min) · Terminal 1

> "Everything you saw is reproducible:
> - `./build.sh corpus.jsonl` and two `./run.sh` commands, with locked dependencies;
> - every TigerGraph step in a trace has a `call_id` and timestamp that match a line in our query log;
> - one command checks all of it."

Run it live:
```
python -m r2.check answers_public.jsonl answers_hidden.jsonl
```
It prints **OK**: fields present, trace tokens add up, every TigerGraph step is in the log, and
`metrics.json` matches a recomputation.

**If they pick a hidden question to reproduce** (say `r2-0XX`):
```
python -m r2.run questions_hidden.jsonl repro.jsonl --only r2-0XX --fresh
```
Then compare it with that line in `answers_hidden.jsonl`. Say this **before** it finishes:
> "The TigerGraph steps are deterministic, so you'll see the same queries and rows. The LLM is at
> temperature 0, but hosted models can vary their wording slightly. When we compared two full public
> runs, the **status was identical on all 50 questions**; what varied was phrasing."

## 6. Results and efficiency (45 s) · tab: README results table, or `metrics.json`

> "On the public set we score **96.2%** fact by fact in the submitted run, and **96 to 98%** across four
> full runs. Citation recall against the published supporting documents is **97.6%**.
>
> About **8,700 tokens** per question including the model's thinking, about **13 seconds** median, and
> **78 cents** for all 100 questions.
>
> We chose the model by measurement, not by brand. On identical questions, Gemini 4 Argon matched our
> accuracy at six times the cost and three times the latency, and Flash-Lite was faster but missed
> conflicting-source questions. Gemini 3.8 Flash was the best accuracy per dollar."

## 7. Close (20 s)

> "Three things to remember:
> 1. **The graph is built without an LLM**, so it's exact, repeatable and free.
> 2. **TigerGraph does real work at answer time**: multi-hop evidence, counting, and BM25 search inside the graph.
> 3. **The agent knows the difference between newer and more authoritative, and between unknown and false.**
>
> Thank you."

---

## If something goes wrong (stay calm and narrate it)

| Problem | What you see | What to do and say |
|---|---|---|
| TigerGraph suspended | red **TigerGraph offline** dot, or a "workspace suspended?" message | "Savanna auto-suspends idle workspaces; resuming takes a minute." Resume it at tgcloud.io and meanwhile walk through a stored trace in `answers_hidden.jsonl`. |
| A slow answer (>30 s) | the progress bar keeps running | "It's doing another round: you'll see a reflect step in the trace." Let it finish. |
| An answer you didn't expect | anything | Read the explanation and citations aloud, then open the cited document. **Never argue with the screen.** "Let's check the source." |
| A judge's question outside the corpus | `not_in_corpus` | "That's the correct behaviour: the corpus doesn't contain it, so we don't invent it." |
| Wi-Fi drops | errors | Switch to a phone hotspot. The graph and LLM are both cloud APIs. |

---

## Likely judge questions

**"Isn't the authority ranking hand-written?"**
It's a general rule about *publishers* ("signed", "jury", "blog", "fan"), read from each record's
`Source:` line, and it never looks at questions. It's a hint: the prompt tells the agent to read the
content, and a later signed record can still supersede an earlier one. Examples: the v1.0 venue
assignment replacing draft v0.7, and the binding heat bulletin replacing the published schedule.

**"Did you tune it on the public questions?"**
We used them as a development set, as intended. There are no question regexes, no qids and no answers in
the code. Every fix addresses a *class* of failure:
- the event matcher's hard constraints on numbers and gender;
- the grounding check;
- passage selection by sentence for long articles;
- evidence-linked citations.

The hidden set was run once, on the tagged code.

**"Why not embeddings or a vector database?"**
BM25 inside TigerGraph is deterministic, needs no embedding model or extra service, and costs zero tokens.
Most questions are answered from structured vertices anyway. Full text is for "why" questions and for
records referred to by a date or a claim.

**"What happens when the corpus doesn't have it?"**
The resolver returns nothing instead of a nearest neighbour. The trace shows the empty query, and the
status is `not_in_corpus`. For a list of years, we answer `partial` and name the missing ones.

**"How do we know the TigerGraph calls in the trace really happened?"**
Every TigerGraph step's `call_id` and timestamp match `logs/tigergraph_queries.jsonl`, and `r2.check`
verifies that for every answer. Run it.

**"How did you pick the LLM?"**
We ran Gemini 3.8 Flash, Gemini 4 Argon, Gemini 3.1 Pro and Flash-Lite on the same public questions and
compared accuracy, citation precision and recall, tokens, latency and cost (`scripts/compare.py`). Our
first submission ran on Groq's gpt-oss-120b and scored 92.5%; it's archived in the repo for comparison.

**"Why 13 seconds per answer?"**
Most of it is the model thinking; TigerGraph answers in about a second per query. A faster model
(Flash-Lite, ~5 s) lost accuracy on conflicting-source questions, and accuracy is worth four times
efficiency in the scoring.

**"Are your token counts honest?"**
Yes. Gemini's API leaves the billed thinking tokens out of `completion_tokens`, so we count
`total − prompt` as output. Our reported cost is what Google bills.

**"What are the weaknesses?"**
- Team medal strings in the infoboxes have no separators, so team medals are found by matching a name
  inside the string.
- Hosted LLMs vary slightly between runs, in wording rather than status.
- The authority hint is a heuristic: it guides the model, it doesn't decide.

Naming your own weaknesses builds trust. Say them plainly.

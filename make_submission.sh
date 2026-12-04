#!/usr/bin/env bash
# Collect the Round 2 deliverables into submission/ and verify them.
#   ./make_submission.sh [questions_public.jsonl]
set -euo pipefail
cd "$(dirname "$0")"
PY="${PYTHON:-python}"
GOLD="${1:-questions_public.jsonl}"
for f in answers_public.jsonl answers_hidden.jsonl outputs/graph_counts.json logs/tigergraph_queries.jsonl; do
  [ -f "$f" ] || { echo "missing $f (run build.sh and both run.sh commands first)"; exit 1; }
done
ARGS=(--public answers_public.jsonl --hidden answers_hidden.jsonl --out metrics.json)
[ -f "$GOLD" ] && ARGS+=(--gold "$GOLD")
"$PY" -m r2.metrics "${ARGS[@]}" > /dev/null
"$PY" -m r2.check answers_public.jsonl answers_hidden.jsonl
mkdir -p submission
cp answers_public.jsonl answers_hidden.jsonl metrics.json submission/
cp outputs/graph_counts.json submission/graph_counts.json
cp logs/tigergraph_queries.jsonl submission/tigergraph_query_log.jsonl
cp answers_public.jsonl.meta.json answers_hidden.jsonl.meta.json submission/ 2>/dev/null || true
# 3-pipeline comparison on the public questions (RAG, GraphRAG, Agentic GraphRAG), from run_pipelines.sh
if [ -f outputs/pipelines/comparison.json ]; then
  "$PY" -m r2.compare_pipelines > /dev/null           # recompute from the answer files
  mkdir -p submission/pipelines
  cp outputs/pipelines/comparison.json submission/pipelines/
  cp outputs/pipelines/answers_public_rag.jsonl* outputs/pipelines/answers_public_graphrag.jsonl* submission/pipelines/
  cp logs/pipelines/tigergraph_queries.jsonl submission/pipelines/graphrag_tigergraph_query_log.jsonl
else
  echo "note: outputs/pipelines/comparison.json missing; run ./run_pipelines.sh questions_public.jsonl"
fi
echo
echo "submission/ is ready:"
ls -la submission
echo
echo "Submission tag: round2-submission-v2 (already on GitHub). For a new submission, commit, then tag a new name and push it."

#!/usr/bin/env bash
# The 3-pipeline comparison on the public questions (same LLM for all three):
#   ./run_pipelines.sh questions_public.jsonl
# RAG and GraphRAG answers go to outputs/pipelines/ (GraphRAG's TigerGraph calls to
# logs/pipelines/); Agentic GraphRAG is the submitted answers_public.jsonl from run.sh.
# Writes outputs/pipelines/comparison.json and prints the table.
set -euo pipefail
cd "$(dirname "$0")"
Q="${1:?usage: ./run_pipelines.sh questions_public.jsonl}"
PY="${PYTHON:-python}"
[ -f answers_public.jsonl ] || { echo "run ./run.sh $Q answers_public.jsonl first (Agentic GraphRAG)"; exit 1; }
mkdir -p outputs/pipelines
"$PY" -m r2.baselines rag "$Q" outputs/pipelines/answers_public_rag.jsonl
R2_SET_LOG_DIR=logs/pipelines "$PY" -m r2.baselines graphrag "$Q" outputs/pipelines/answers_public_graphrag.jsonl
"$PY" -m r2.compare_pipelines

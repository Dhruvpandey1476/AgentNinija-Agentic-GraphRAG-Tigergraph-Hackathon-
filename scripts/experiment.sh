#!/usr/bin/env bash
# Development experiment: run the public questions with one LLM model, without
# touching the submission files or the submission query log.
#   scripts/experiment.sh <name> <model> <price_in_per_M> <price_out_per_M> [extra r2.run args]
# Writes outputs/exp/<name>.jsonl (+ .meta.json) and logs/exp/tigergraph_queries.jsonl,
# then prints the public score.
set -euo pipefail
cd "$(dirname "$0")/.."
NAME="$1"; MODEL="$2"; PIN="$3"; POUT="$4"; shift 4
mkdir -p outputs/exp
export R2_SET_LLM_PROVIDER=gemini R2_SET_LLM_MODEL="$MODEL" R2_SET_PRICE_INPUT_PER_M="$PIN" R2_SET_PRICE_OUTPUT_PER_M="$POUT"
export R2_SET_LOG_DIR=logs/exp R2_SET_LLM_TOKENS_PER_MINUTE=0 R2_SET_LLM_FALLBACK_KEYS= PYTHONIOENCODING=utf-8
python -m r2.run questions_public.jsonl "outputs/exp/$NAME.jsonl" --workers "${WORKERS:-6}" "$@" \
  > "outputs/exp/$NAME.log" 2>&1 || true
tail -2 "outputs/exp/$NAME.log"
python -m r2.score questions_public.jsonl "outputs/exp/$NAME.jsonl" | tail -1

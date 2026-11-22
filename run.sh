#!/usr/bin/env bash
# One-command run:  ./run.sh questions.jsonl answers.jsonl
# Answers every question (resumable), then refreshes metrics.json from the
# answer files that exist. Add --fresh to start a file over.
set -euo pipefail
cd "$(dirname "$0")"
Q="${1:?usage: ./run.sh questions.jsonl answers.jsonl [--fresh]}"
A="${2:?usage: ./run.sh questions.jsonl answers.jsonl [--fresh]}"
shift 2
PY="${PYTHON:-python}"
"$PY" -m r2.run "$Q" "$A" "$@"
PUB="${PUBLIC_ANSWERS:-answers_public.jsonl}"
HID="${HIDDEN_ANSWERS:-answers_hidden.jsonl}"
GOLD="${PUBLIC_QUESTIONS:-questions_public.jsonl}"
if [ -f "$PUB" ]; then
  ARGS=(--public "$PUB" --out metrics.json)
  [ -f "$HID" ] && ARGS+=(--hidden "$HID")
  [ -f "$GOLD" ] && ARGS+=(--gold "$GOLD")
  "$PY" -m r2.metrics "${ARGS[@]}" > /dev/null && echo "[metrics] metrics.json updated"
fi

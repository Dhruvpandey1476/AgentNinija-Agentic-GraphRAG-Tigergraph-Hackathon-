#!/usr/bin/env bash
# One-command build:  ./build.sh corpus.jsonl
# Parses the corpus, (re)creates the TigerGraph schema, loads every vertex and
# edge, installs the queries, and writes outputs/graph_counts.json.
set -euo pipefail
cd "$(dirname "$0")"
CORPUS="${1:?usage: ./build.sh corpus.jsonl}"
PY="${PYTHON:-python}"
[ -f .env ] || { echo "missing .env (copy .env.example and fill it in)"; exit 1; }
"$PY" -m pip install -q -r requirements.lock
"$PY" -m r2.build "$CORPUS"

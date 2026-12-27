#!/usr/bin/env bash
# Reproduce the five-collection quantized-descriptor sweep (Table S12).
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BIN="${FG_BIN:-$ROOT/fg}"
OUT="${OUT_DIR:-$ROOT/reproduced/quantized}"
DATASETS="${DATASETS:-audio mnist enron trevi gist}"

if [[ ! -x "$BIN" ]]; then
  echo "error: $BIN not found; build it with: cd \"$ROOT\" && make" >&2
  exit 1
fi

mkdir -p "$OUT"
cd "$ROOT"

for d in $DATASETS; do
  for q in 0 4 8 16; do
    CAS_QBITS="$q" "$BIN" "$d" cascade 0 100 1 0 \
      > "$OUT/${d}_${q}.log" 2>&1
    echo "$d $q done"
  done
done
echo "ALL_QUANT_DONE"

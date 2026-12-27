#!/usr/bin/env bash
# VERNIER ablations: descriptor dimension r, random subspace, and norm-order
# traversal.  The collection is loaded once per run and reused across r.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BIN="${FG_BIN:-$ROOT/fg}"
OUT="${OUT_DIR:-$ROOT/reproduced/ablation}"

if [[ ! -x "$BIN" ]]; then
  echo "error: $BIN not found; build it with: cd \"$ROOT\" && make" >&2
  exit 1
fi

if [[ $# -gt 0 ]]; then
  DATASETS=("$@")
else
  DATASETS=(audio trevi gist)
fi

mkdir -p "$OUT"
cd "$ROOT"

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export NR_K=100
export CAS_R=32
export CAS_BLOCK=64
export CAS_ITERS=12
export CAS_SAMPLE=10000
export CAS_REPS=3
export CAS_CS=1.0

for ds in "${DATASETS[@]}"; do
  echo "=== $ds r sweep ==="
  CAS_RS=8,16,32,64 "$BIN" "$ds" cascade 0 100 > "$OUT/${ds}_rs.log" 2>&1
  echo "=== $ds random subspace ==="
  CAS_SUB=rand "$BIN" "$ds" cascade 0 100 > "$OUT/${ds}_rand.log" 2>&1
  echo "=== $ds norm-order traversal ==="
  CAS_ORDER=norm "$BIN" "$ds" cascade 0 100 > "$OUT/${ds}_norm.log" 2>&1
done
echo "ALL_ABLATION_DONE"

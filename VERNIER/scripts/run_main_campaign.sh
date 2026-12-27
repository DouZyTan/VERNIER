#!/usr/bin/env bash
# VERNIER exact and approximate campaign with the NormRank exact reference.
# Defaults reproduce the campaign settings for the nine collections below.
# Pass dataset names as arguments to run a subset, for example:
#   bash scripts/run_main_campaign.sh audio gist
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BIN="${FG_BIN:-$ROOT/fg}"
OUT="${OUT_DIR:-$ROOT/reproduced/main_campaign}"

if [[ ! -x "$BIN" ]]; then
  echo "error: $BIN not found; build it with: cd \"$ROOT\" && make" >&2
  exit 1
fi

if [[ $# -gt 0 ]]; then
  DATASETS=("$@")
else
  DATASETS=(audio mnist enron trevi mirflickrr gist hn imagenet tiny5m)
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
export CAS_KS=1,5,10,20,30,40,50,60,70,80,90,100
export CAS_ANGLE=1
export CAS_CS=1.0,1.05,1.1,1.2,1.35,1.5,1.75,2.0

for ds in "${DATASETS[@]}"; do
  echo "=== $ds VERNIER start ==="
  "$BIN" "$ds" cascade 0 100 > "$OUT/${ds}_cascade.log" 2>&1
  echo "=== $ds VERNIER exit $? ==="
  echo "=== $ds NormRank start ==="
  NR_UBS=100 NR_BENCH=1 NR_TAG=exact NR_REPS=3 \
    "$BIN" "$ds" normrank 0 100 1.0 > "$OUT/${ds}_nr_exact.log" 2>&1
  echo "=== $ds NormRank exit $? ==="
done
echo "ALL_CAMPAIGN_DONE"

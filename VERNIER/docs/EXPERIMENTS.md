# Experiment configurations and reproduction

All commands below are run from the repository root after `make` produces
`./fg`.  Use `OMP_NUM_THREADS=1` for single-threaded timing as in the paper.
The reported wall-clock measurements used an Intel Core i7-12700H CPU at
2.30 GHz with 64 GB RAM under Ubuntu 24.04.1 LTS.  Work counts are deterministic
for a fixed build and input.  Timings depend on the machine.

## Command line

```text
./fg <dataset> <algorithm> <blocks> <queries> <c> <norm_low>
```

- `dataset`: a name from `docs/DATASETS.md`, for example `audio`, `gist`, or
  `sift10m`.
- `algorithm`: `cascade` for VERNIER, `normrank` for NormRank-Scan, `fargo`
  for the FARGO baseline, `normlsf` for the NormLSF baseline, or `both` for
  FARGO plus NormRank.
- `blocks`: `0` for the default norm partition, or a positive block count for
  `PartitionNR`.
- `queries`: number of queries, normally `100`.
- `c`: approximate factor (`1` for exact mode).
- `norm_low`: optional lower norm cutoff for NormRank (`0` in reported runs).

Example exact VERNIER query:

```bash
export VERNIER_AUDIO_DIR=/path/to/audio_legacy
OMP_NUM_THREADS=1 ./fg audio cascade 0 100 1 0
```

## VERNIER configuration variables

The defaults in the code match the reported operating point unless a script
overrides them.

| Variable | Reported setting | Meaning |
| --- | --- | --- |
| `CAS_R` | `32` | Descriptor dimension `r`. |
| `CAS_BLOCK` | `64` | Number of norm-ordered objects per lazy block. |
| `CAS_ITERS` | `12` | Power iterations for the data-dependent basis. |
| `CAS_SAMPLE` | `10000` | Uniform sample size used to estimate the basis. |
| `CAS_REPS` | `3` (campaign), `1` (quantized) | Query repetitions for timing. |
| `CAS_CS` | `1.0,1.05,1.1,1.2,1.35,1.5,1.75,2.0` | Approximate factor ladder. |
| `CAS_KS` | `1,5,10,...,100` | Requested prefixes for per-k diagnostics. |
| `CAS_ANGLE` | `1` | Emit `CSANGLE` descriptor-geometry records. |
| `CAS_QBITS` | `0`, `4`, `8`, `16` | Unquantized, 4-bit, 8-bit, or 16-bit descriptor storage. |
| `CAS_RS` | `8,16,32,64` | Descriptor-dimension ladder in the ablation. |
| `CAS_SUB` | `rand` | Use a random rather than data-dependent subspace. |
| `CAS_ORDER` | `norm` | Force norm-order traversal as an ablation. |
| `CAS_AUDIT` | `gt` or `stage` | Candidate-reuse verification mode. |
| `CAS_AUDIT_CS` | `1.05` (default) | Stage-1 approximate factor ladder for `CAS_AUDIT=stage`. |
| `CAS_BLOCKS` | unset | Comma-separated block sizes overriding `CAS_BLOCK`. |
| `CAS_DEBUG` | unset | Emit missing-rank diagnostics. |
| `CAS_STATS` | unset | Emit timing/count breakdown records. |
| `CAS_NORESCAN` | unset | Disable block rescanning (debug). |
| `CAS_IDEAL` | unset | Emit the exact-frontier validation record. |

## Main exact and approximate campaign

The default nine-collection campaign is reproduced by:

```bash
export OMP_NUM_THREADS=1
bash scripts/run_main_campaign.sh
```

It sets `NR_K=100`, `CAS_R=32`, `CAS_BLOCK=64`, `CAS_ITERS=12`,
`CAS_SAMPLE=10000`, `CAS_REPS=3`,
`CAS_KS=1,5,10,20,30,40,50,60,70,80,90,100`, `CAS_ANGLE=1`, and
`CAS_CS=1.0,1.05,1.1,1.2,1.35,1.5,1.75,2.0`, then runs for each dataset in
`audio mnist enron trevi mirflickrr gist hn imagenet tiny5m`:

```bash
./fg "$ds" cascade 0 100
NR_UBS=100 NR_BENCH=1 NR_TAG=exact NR_REPS=3 \
  ./fg "$ds" normrank 0 100 1.0
```

To include the 10M collections or `deep`, pass them as arguments:

```bash
VERNIER_GT_ROOT=/path/to/10m_gt \
  bash scripts/run_main_campaign.sh sift10m spacev10m text2image10m deep
```

For a single 10M run, the same command can be issued directly.  The campaign
logs used for the manuscript and supplement are included in
`results/main_campaign/`.

## Quantized-descriptor sweep

The five-collection, four-precision sweep is reproduced by:

```bash
export VERNIER_AUDIO_DIR=/path/to/audio_legacy
bash scripts/run_quantized_profiles.sh
```

The script runs, for each collection in `audio mnist enron trevi gist` and each
`q` in `0 4 8 16`:

```bash
CAS_QBITS="$q" ./fg "$d" cascade 0 100 1 0
```

and writes logs under `reproduced/quantized/` by default.  The bundled raw
logs are in `results/quantized/`.  To print the normalized Table S12 rows and
check the byte counts and interval counts:

```bash
python3 scripts/summarize_quantized_profiles.py
# or against a fresh sweep:
python3 scripts/summarize_quantized_profiles.py reproduced/quantized
```

## Ablation campaign

The descriptor-dimension, random-subspace, and norm-order ablations on `audio`,
`trevi`, and `gist` are reproduced by:

```bash
bash scripts/run_ablation.sh
```

The script uses `OMP_NUM_THREADS=1`, `NR_K=100`, `CAS_R=32`, `CAS_BLOCK=64`,
`CAS_ITERS=12`, `CAS_SAMPLE=10000`, `CAS_REPS=3`, and `CAS_CS=1.0`, and runs:

```bash
CAS_RS=8,16,32,64 ./fg "$ds" cascade 0 100
CAS_SUB=rand      ./fg "$ds" cascade 0 100
CAS_ORDER=norm    ./fg "$ds" cascade 0 100
```

The bundled logs are in `results/ablation/`.

## NormRank sweeps

NormRank emits `NRBUILD/NROUT` records when `NR_BENCH=1` is set:

```bash
OMP_NUM_THREADS=1 NR_K=100 NR_BENCH=1 NR_TAG=exact NR_UBS=100 NR_REPS=3 \
  ./fg gist normrank 0 100 1.0
```

Per-k and dense-budget sweeps use `NR_KS` and `NR_UBS` with values drawn from
the campaign scripts.  `NR_FORCE_BANDS` and `NR_NO_OBJECT_TEST` are diagnostic
overrides.  FARGO sweeps use `FARGO_KS` and `FARGO_MS`; `KSWEEP_KS` enables the
per-k diagonal sweep for VERNIER, NormRank, and FARGO.  The bundled dense logs
are in `results/ratio_k/`.

## Verification with reused candidates

Verification with reused candidates is enabled with `CAS_AUDIT` (the variable
and record names retain the historical code identifiers):

```bash
# Reuse exact ground-truth candidates.
CAS_AUDIT=gt ./fg audio cascade 0 100 1 0

# Approximate stage-1 candidates followed by exact stage-2 verification.
CAS_AUDIT=stage CAS_AUDIT_CS=1.05 ./fg audio cascade 0 100 1 0
```

These modes emit `CSAUDQ` per-query records and `CSAUD` summaries.  They do not
change the index used by the regular campaign.

## Output records

The executable writes comma-separated records on standard output.

| Record | Contents |
| --- | --- |
| `CSBUILD` | Dataset, `r`, block size, `N`, dimension. |
| `CSMEM` | Dataset, `r`, `qbits`, descriptor bytes per object, unquantized-descriptor bytes per object, total descriptor bytes, total unquantized-descriptor bytes, base-vector bytes per object. |
| `CSOUT` | Dataset, `r`, block, `c`, mean time in ms, recall, ratio, mean exact inner products `G`, mean interval evaluations `P`, mean blocks scanned, `N`. |
| `CSK` | Per-requested-`k` recall, ratio, and time. |
| `CSANGLE` | Query-to-subspace angle, frontier median descriptor angle, mean endpoint ratio, frontier size, and work counts. |
| `NRBUILD` | Dataset, tag, partition count, average bands, build time, `N`, dimension, `k`, `c`, query count. |
| `NROUT` | Dataset, tag, `UB`, repetition, mean time, recall, ratio, and cumulative work counts. |
| `NRK`, `NRKR` | Per-`k` NormRank recall and ratio records. |
| `NRKSW` | NormRank time-vs-`k` sweep record. |
| `FARGOSW`, `FARGOOUT` | FARGO time-vs-`k` and candidate-budget records. |
| `CSAUDQ`, `CSAUD` | Candidate-reuse verification per-query and summary records. |

The `summarize_quantized_profiles.py` parser reads the `CSMEM` and `CSOUT`
records from the `c=1` row and reproduces the normalized Table S12 values.

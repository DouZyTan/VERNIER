# VERNIER

Reference implementation and experiment harness for the paper
**Deterministic Directional Bounds for Verification-Optimal Maximum Inner Product Search**.

VERNIER indexes each object by its projection onto a data-dependent
low-dimensional subspace and its exact residual norm.  The resulting sound
two-sided interval is evaluated in the projected dimension and scanned in
two-frontier best-first order over the unread norm suffix and the stored
interval endpoints.  The same harness includes the NormRank-Scan baseline,
the FARGO and NormLSF baseline modules used in the experiments, quantized
descriptor storage, and candidate-reuse stage-2 verification.

## Provenance and FARGO citation

This repository is built on the public FARGO implementation and retains
FARGO as a baseline in the experiments.  Please cite FARGO when using that
codebase or the baseline module:

X. Zhao, B. Zheng, X. Yi, X. Luan, C. Xie, X. Zhou and C. S. Jensen.
FARGO: fast maximum inner product search via global multi-probing.
*Proceedings of the VLDB Endowment*, 16(5):1100-1112, 2023.

```bibtex
@article{fargo,
  title   = {{FARGO}: fast maximum inner product search via global multi-probing},
  author  = {Zhao, Xi and Zheng, Bolong and Yi, Xiaomeng and Luan, Xiaofan and Xie, Charles and Zhou, Xiaofang and Jensen, Christian S.},
  journal = {Proceedings of the VLDB Endowment},
  volume  = {16},
  number  = {5},
  pages   = {1100--1112},
  year    = {2023}
}
```

## Layout

```text
src/                  C++ implementation and evaluation harness
scripts/              Reproduction runners and Table S12 summarizer
docs/DATASETS.md      Public dataset sources, expected paths, and file formats
docs/EXPERIMENTS.md   Complete environment variables, commands, and log records
results/              Unmodified raw logs from the reported campaigns
Makefile              Builds ./fg
```

Key source files:

- `src/cascade.h`, `src/cascade.cpp`: VERNIER descriptor construction, exact
  and quantized descriptors, frontier-best-first search, and candidate reuse.
- `src/normrank.h`, `src/normrank.cpp`: NormRank-Scan baseline.
- `src/main.cpp`: command line, dataset branches, campaign options, and
  standard-output records.
- `src/Preprocess.h`, `src/Preprocess.cpp`, `src/StructType.h`,
  `src/basis.h`, `src/basis.cpp`, `src/fastL2_ip.h`, `src/performance.h`:
  data loading, benchmark generation, timing, and inner-product utilities.
- `src/alg.h`, `src/alg.cpp`, `src/mf_alsh.h`, `src/mf_alsh.cpp`,
  `src/normlsf.h`, `src/normlsf.cpp`: FARGO and NormLSF baseline modules used
  by the comparison harness.

## Requirements

- Linux or WSL with `g++` (C++11 and OpenMP support) and GNU `make`.
- Python 3 (standard library only) for the Table S12 summary script.
- Public datasets placed as described in `docs/DATASETS.md`.
- The default build uses `-march=haswell`.  On another x86-64 machine use
  `make ARCH="-march=native"`, or select an architecture supported by the
  compiler.

## Build

From the repository root:

```bash
make
```

This creates `./fg`.  Remove build outputs with `make clean`.

## Quick start

Point the harness at the datasets:

```bash
export VERNIER_DATA_ROOT=/path/to/datasets
export VERNIER_GT_ROOT=/path/to/10m_ground_truth
export VERNIER_AUDIO_DIR=/path/to/audio_legacy
```

Run exact VERNIER on the legacy audio input:

```bash
OMP_NUM_THREADS=1 CAS_QBITS=0 ./fg audio cascade 0 100 1 0
```

The arguments are `dataset`, `algorithm`, `blocks`, `queries`, `c`, and
`norm_low`.  `algorithm` can be `cascade`, `normrank`, `fargo`, `normlsf`, or
`both`.  Set `CAS_QBITS=4`, `8`, or `16` for quantized descriptor storage;
unset or `0` keeps the unquantized descriptor.

## Reproducing the experiments

- Quantized-descriptor sweep and Table S12, using the bundled logs:

  ```bash
  python3 scripts/summarize_quantized_profiles.py
  ```

- Fresh quantized-descriptor sweep:

  ```bash
  VERNIER_AUDIO_DIR=/path/to/audio_legacy \
    bash scripts/run_quantized_profiles.sh
  ```

- Main exact and approximate campaign:

  ```bash
  bash scripts/run_main_campaign.sh
  ```

- Descriptor-dimension, random-subspace, and norm-order ablations:

  ```bash
  bash scripts/run_ablation.sh
  ```

Fresh runs write to `reproduced/` under the repository root by default.  See
`docs/EXPERIMENTS.md` for complete configurations, environment variables,
10M dataset commands, candidate-reuse commands, and record formats.
`docs/DATASETS.md` lists the public sources and the exact expected filenames
and binary formats.

## Bundled raw logs

`results/` contains the unmodified raw logs from the reported campaign runs,
organized into `quantized/`, `main_campaign/`, `ablation/`, and `ratio_k/`.
These include the `CSBUILD`, `CSMEM`, `CSOUT`, `CSK`, `CSANGLE`, `NRBUILD`,
`NROUT`, and related records used for the tables and figures.  Work counts are
deterministic for a fixed build and input; wall-clock timings are specific to
the host described in the manuscript.

# Dataset layout and preparation

The repository does not redistribute dataset vectors.  It expects the public
collections listed in Table 1 of the manuscript and Table S2 of the supplement.
The harness reads row-major vectors from `.fvecs`, `.fbin`, and `.u8bin` files,
and reads exact top-100 ground truth from `.ben` files.  When a `.ben` file is
missing, the harness computes exact top-100 neighbours by brute force on the
first run and saves the result if the destination directory exists.

## Path configuration

Three environment variables control where the harness looks for data.

| Variable | Default | Purpose |
| --- | --- | --- |
| `VERNIER_DATA_ROOT` | `/mnt/d/Datasets` | Root directory containing the collection subdirectories listed below. |
| `VERNIER_GT_ROOT` | `/mnt/d/TotalCode/FARGO-main/tmp/prep10m` | Directory containing the three `.ben` files for the 10M collections. |
| `VERNIER_AUDIO_DIR` | `./../../wd/dataset/` | Legacy audio directory containing `audio.data_new` and `MIPS/audio.ben`. |

Set the variables when the data live elsewhere, for example:

```bash
export VERNIER_DATA_ROOT=/data/vernier
export VERNIER_GT_ROOT=/data/vernier/ground_truth
export VERNIER_AUDIO_DIR=/data/vernier/audio_legacy
```

## Expected files

### Collections in the main tables

| Dataset argument | Base vectors | Query vectors | Ground truth |
| --- | --- | --- | --- |
| `audio` | `$VERNIER_AUDIO_DIR/audio.data_new` | first 100 base rows used as queries | `$VERNIER_AUDIO_DIR/MIPS/audio.ben` |
| `mnist` | `<root>/mnist/mnist_base.fvecs` | `<root>/mnist/mnist_query.fvecs` | `<root>/mnist/mnist.ben` |
| `enron` | `<root>/enron/enron_base.fvecs` | `<root>/enron/enron_query.fvecs` | `<root>/enron/enron.ben` |
| `trevi` | `<root>/trevi/trevi_base.fvecs` | `<root>/trevi/trevi_query.fvecs` | `<root>/trevi/trevi.ben` |
| `mirflickrr` | `<root>/mirflickrr/mirflickr_base.fvecs` | `<root>/mirflickrr/mirflickr_query.fvecs` | `<root>/mirflickrr/mirflickrr.ben` |
| `gist` | `<root>/gist/gist_base.fvecs` | `<root>/gist/gist_query.fvecs` | computed on the fly from the query file |
| `hn` | `<root>/hn/hn_base.fvecs` | `<root>/hn/hn_query.fvecs` | `<root>/hn/hn.ben` |
| `imagenet` | `<root>/imagenet/imagenet_base.fvecs` | `<root>/imagenet/imagenet_query.fvecs` | `<root>/imagenet/imagenet.ben` |
| `tiny5m` | `<root>/tiny5m/tiny5m_base.fvecs` | `<root>/tiny5m/tiny5m_query.fvecs` | `<root>/tiny5m/tiny5m_mips.ben` |
| `sift10m` | `<root>/DL10M/sift10m_base.u8bin` | `<root>/DL10M/sift10m_query.u8bin` | `$VERNIER_GT_ROOT/sift10m.ben` |
| `spacev10m` | `<root>/SPACEV10m/spacev10m_base.fvecs` | `<root>/SPACEV10m/query.fvecs` | `$VERNIER_GT_ROOT/spacev10m.ben` |
| `text2image10m` | `<root>/text2image/base.10M.fbin` | `<root>/text2image/text2image_query.fvecs` | `$VERNIER_GT_ROOT/text2image10m.ben` |

Here `<root>` is `$VERNIER_DATA_ROOT`.  The `text2image10m` branch loads at most
9,999,900 base rows, excluding the query rows at the tail of the base as in the
manuscript.

### Auxiliary collection

The unit-norm `deep` collection used in the approximate-nearest-neighbor
comparison follows the generic layout
`<root>/deep/deep_base.fvecs`, `<root>/deep/deep_query.fvecs`, and
`<root>/deep/deep.ben`.

### Legacy unknown-dataset fallback

Dataset names not handled by the branches above use the original FARGO harness
fallback relative to `./../../wd/dataset/`, with `MIPS/<dataset>.ben`.  The
paper's collections do not use this fallback when the variables above are set.

## File formats

All binary integers and floats are little-endian.

- `.fvecs`: a sequence of records, each consisting of an `int32` dimension
  followed by that many `float32` coordinates.
- `.fbin`: `int32 N`, `int32 d`, followed by `N * d` row-major `float32` values.
- `.u8bin`: `int32 N`, `int32 d`, followed by `N * d` row-major `uint8` values.
  The harness widens each coordinate to `float32` without rescaling.
- `.ben`: `int32 Q`, `int32 k`, followed by `Q * k` `int32` zero-based object
  identifiers, then `Q * k` `float32` inner-product scores.  The scores are used
  for ratio reporting and are recomputed from raw vectors by the harness.  A
  standard `.ivecs` identifier file can also be supplied when its filename ends
  in `.ivecs`; the harness then computes the exact scores from the raw vectors.

## Public sources

The collections are public.  The sources listed in the supplement are:

- **audio**: `http://www.cs.princeton.edu/cass/audio.tar.gz`
- **mnist**: `https://github.com/cvdfoundation/mnist` (mirror of the original
  MNIST archives)
- **trevi**: `http://phototour.cs.washington.edu/patches/default.htm`
- **mirflickr**: `https://press.liacs.nl/mirflickr/mirdownload.html`
- **enron**: `https://www.cs.cmu.edu/~enron/` from the May 7, 2015 version of
  the CMU Enron Email Dataset
- **gist**: `http://corpus-texmex.irisa.fr/` GIST descriptors from INRIA TEXMEX
- **imagenet** and **tiny5m**: CUHK GQR repository,
  `https://www.cse.cuhk.edu.hk/systems/hash/gqr/datasets.html`
- **hn**: ClickHouse Hacker News sample,
  `https://clickhouse.com/docs/get-started/sample-datasets/hacker-news-vector-search`.
  The paper embeds the first 1,001,272 postings with Google's
  `text-embedding-004` model into 768-dimensional unit-norm vectors.
- **sift10m**, **text2image10m**: Big ANN Benchmarks,
  `https://big-ann-benchmarks.com/`.  Bases are capped at the benchmark size,
  and the text-to-image base excludes the query rows.
- **spacev10m**: SpaceV 1B vectors from the Microsoft SPTAG repository,
  `https://github.com/microsoft/SPTAG/tree/main/datasets/SPACEV1B`.  The
  direct download links on the original Big ANN Benchmarks page return a
  public access error, so the Microsoft SPTAG repository is listed here.

Except for the unit-norm ClickHouse embeddings and the effectively
unit-normalized text-to-image embeddings, vectors are used as distributed
without centering, normalization, or whitening.  Each paper experiment uses the
first 100 queries of a collection and the exact top-100 ground truth (`k=50` on
`audio`).

## Preparing `.ben` ground truth

The `.ben` files can be prepared once and reused.

1. Convert or download each basis and query set using the public source above.
2. Put the files at the paths in the tables above.
3. If a `.ben` file is absent, run any command that loads the collection.  The
   loader prints `MAKING BENMARK` and writes the `.ben` file to the configured
   location.  For `gist` the file path is empty, so ground truth is recomputed
   on every run.
4. Confirm that the first two integers in the `.ben` header are `Q=100` and
   `k=100` (`Q=100`, `k=100` for the stored benchmark files used by the paper).

The `.ben` files and dataset vectors are not part of this repository.

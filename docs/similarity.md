# Dialect similarity and distance

Use `sincomp.metrics.dialect_chi2_similarity()` to score how similar the
pronunciation-feature distributions of dialects are, and
`sincomp.metrics.dialect_distances()` to express the same relationship
as distances. Both return a matrix with one row per source dialect and
one column per target dialect.

## Input layout

For a NumPy input, each row represents a character. Each dialect occupies
a contiguous block of `n_features` columns (five by default for
initial, medial, nucleus, coda, and tone). Cells contain
whitespace-separated feature values; empty strings represent missing
values.

For example, the following array contains two dialect blocks:

```python
import numpy as np

wide = np.array(
    [
        ["x", "∅", "u", "∅", "533", "ɦ", "u", "ɛ", "∅", "31"],
        ["p", "∅", "u", "∅", "533", "ɓ", "∅", "ɛ", "∅", "31"],
        ["ph", "u", "ə", "∅", "45", "ph", "∅", "u", "∅", "44"],
    ],
)
```

## Similarity or distance

```python
from sincomp.metrics import dialect_chi2_similarity, dialect_distances

scores = dialect_chi2_similarity(wide, n_features=5)
print(scores.shape)  # (2, 2)

distances = dialect_distances(wide, n_features=5, metric="entropy")
```

- `dialect_chi2_similarity` computes a normalized chi-square statistic.
  Larger values indicate greater predictive similarity.
- `dialect_distances(metric="entropy")` computes conditional entropies
  and averages the two directions into a distance. Smaller values mean
  that one dialect's feature values predict the other's more strongly.
  The chi-square measure has no distance interpretation for dialect
  sets of different sizes, so only the entropy measure is currently
  supported.

When `dest` is omitted, the functions compare `src` with itself. Pass a
second table as `dest` to compare two different sets of dialects. The
number of features is set by
`n_features` for NumPy inputs, while a wide DataFrame input infers it
from its column groups. `n_jobs=None` runs
sequentially; set `n_jobs` to a job count supported by joblib to
parallelize block calculations.

The underlying measures are directional, so both functions average the
result of comparing `(src, dest)` with the result of comparing
`(dest, src)`; the output does not depend on the order of the two
tables. When `src` and `dest` hold the same dialects, the result is a
square matrix that is exactly symmetric.

## API

See [`sincomp.metrics`](../src/sincomp/metrics.py) for the function
docstrings and their parameters.

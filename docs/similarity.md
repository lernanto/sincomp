# Dialect similarity and conditional entropy

Use `sincomp.metrics.chi2_similarity()` to score dialect similarity and
`sincomp.metrics.conditional_entropy()` to measure how well source dialects
predict destination dialects. Both functions return a directional matrix with
one row per source dialect and one column per destination dialect.

## Input layout

The metrics consume feature tables whose selected features have already been
constructed by the caller. For NumPy inputs, each row represents a character,
and each source dialect occupies a contiguous block of `n_features` columns;
a NumPy destination occupies `n_targets` columns per dialect.
DataFrame inputs use `(dialect, feature)` column groups. Each cell contains
whitespace-separated tokens; an empty string represents a missing value.
Multiple values in one cell are separated by spaces, for example
`"∅ u"`. Missing values must be empty strings; NaN values are rejected.
Each feature block is binary-vectorized and L1-normalized. Duplicate tokens
within one cell therefore count only once.

Scores of dialect pairs without enough observations are NaN: a pair whose
features never co-occur cannot be scored, and neither can a feature that
takes a single value in the chi-square measure. The per-feature maxima and
minima skip these unknown scores; a dialect pair whose every source feature
is unknown scores NaN. A destination feature without any value contributes
0 to both measures.

## Directional measures

In the example below, the crossed features of the source dialects are
compared with the raw features of the destination dialects, so the features
are built before the metrics are called:

```python
import itertools

import numpy as np
import pandas as pd

from sincomp.metrics import conditional_entropy
from sincomp.preprocessing import long_to_wide

# the long-form records of two dialects, one row per character
long = pd.DataFrame([
    ("08533", "0024", "x", "∅", "u", "∅", "533"),
    ("08533", "0028", "p", "∅", "u", "∅", "533"),
    ("08533", "0059", "ph", "u", "ə", "∅", "45"),
    ("23C57", "0024", "ɦ", "u", "ɛ", "∅", "31"),
    ("23C57", "0028", "ɓ", "∅", "ɛ", "∅", "31"),
    ("23C57", "0059", "ph", "∅", "u", "∅", "44"),
], columns=[
    "did", "cid", "initial", "medial", "nucleus", "coda", "tone",
])

# cross the five raw features pairwise
features = ["initial", "medial", "nucleus", "coda", "tone"]
for first, second in itertools.combinations(features, 2):
    long[f"{first}_{second}"] = (
        long[first].astype(str) + "_" + long[second].astype(str)
    )
pairs = [
    f"{first}_{second}"
    for first, second in itertools.combinations(features, 2)
]

# the crossed features of the source dialects and the raw features of
# the destination dialects
source = long_to_wide(
    long,
    index="cid",
    columns="did",
    values=pairs,
    aggfunc=lambda values: " ".join(values.dropna()),
    fill_value="",
)
dest = long_to_wide(
    long,
    index="cid",
    columns="did",
    values=features,
    aggfunc=lambda values: " ".join(values.dropna()),
    fill_value="",
)

entropies = conditional_entropy(source, dest)

# normalize every destination column by the destination dialect's
# conditional entropy of predicting itself, clip negative excess
# uncertainties to zero, and zero the diagonal
values = entropies.to_numpy(copy=True)
values -= np.nan_to_num(values.diagonal(), nan=0.0)
np.clip(values, 0.0, None, out=values)
np.fill_diagonal(values, 0.0)
distances = pd.DataFrame(
    (values + values.T) / 2,
    index=entropies.index,
    columns=entropies.columns,
)
print(distances.shape)  # (2, 2)
```

- `chi2_similarity` compares every source feature with every target feature
  and keeps the largest standardized chi-square score for each target feature,
  averaging these maxima over the target features. Larger values indicate
  greater similarity.
- `conditional_entropy` computes the conditional entropy from each source
  dialect to each destination dialect, keeping the lowest conditional entropy
  over the source features for each destination feature and summing these
  minima over the destination features. Smaller values indicate stronger
  predictive power.

The measures are returned in the requested direction. They are not
symmetrized; when a symmetric distance is needed, callers can normalize
every destination column against the self-entropy on the diagonal and
combine the forward and reverse results themselves, as the example above
does. The `sincomp dialect-distances` CLI writes a symmetric
conditional-entropy matrix the same way: it normalizes every destination
column by the destination dialect's conditional entropy of predicting
itself, clips negative excess uncertainties to zero, zeroes the
diagonal, and averages the result with its transpose.

For NumPy inputs, `n_features` specifies the number of preconstructed source
feature columns per dialect, and `n_targets` the number of target feature
columns per dialect; the two counts are independent, and `n_targets` is
required when `dest` is an array. DataFrame inputs infer both counts from
their column groups. Set `n_jobs` to parallelize block calculations; the
default runs sequentially.

The `sincomp dialect-distances` CLI constructs all unordered pairs of the
selected raw feature columns on each long-form record. If either raw value is
NaN, that record contributes a missing value for that pair. Repeated records
for one character and dialect are joined with spaces. The CLI filters
characters by record coverage across distinct dialects using
`--min-coverage`, whose default is `0.1`. A value in `(0, 1]` is the
required fraction of the dialects, a larger value the required number of
dialects, and a value of `0` or below disables the filtering.

## API

See [`sincomp.metrics`](../src/sincomp/metrics.py) for the function
docstrings and their parameters.

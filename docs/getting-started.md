# Getting started

This walkthrough creates a small simulated dataset, crosses its pronunciation
features pairwise, pivots the long-form records into wide tables, and computes
pairwise conditional entropies. It needs no external data download.

```python
import itertools

import numpy as np

import sincomp.datasets
import sincomp.metrics
import sincomp.preprocessing

dataset = sincomp.datasets.make_dataset(
    initials=["p", "t", "k"],
    medials=["i", "u"],
    nuclei=["a", "i", "u"],
    codas=["n", "k"],
    tones=["1", "2", "3"],
    n_characters=27,
    n_dialects=5,
    n_iter=3,
    seed=0,
)

features = ["initial", "medial", "nucleus", "coda", "tone"]
long = dataset[["cid", "did", *features]].copy()

# cross every pair of the five features
pairs = []
for first, second in itertools.combinations(features, 2):
    pair = f"{first}_{second}"
    observed = long[first].notna() & long[second].notna()
    values = np.full(len(long), np.nan, dtype=object)
    values[observed] = (
        long.loc[observed, first].astype(str)
        + "_"
        + long.loc[observed, second].astype(str)
    )
    long[pair] = values
    pairs.append(pair)

source = sincomp.preprocessing.long_to_wide(
    long,
    index="cid",
    columns="did",
    values=pairs,
    aggfunc=lambda values: " ".join(values.dropna()),
    fill_value="",
)
target = sincomp.preprocessing.long_to_wide(
    long,
    index="cid",
    columns="did",
    values=features,
    aggfunc=lambda values: " ".join(values.dropna()),
    fill_value="",
)

entropies = sincomp.metrics.conditional_entropy(source, target)

# normalize every destination column by the destination dialect's
# conditional entropy of predicting itself, clip negative excess
# uncertainties to zero, and zero the diagonal
values = entropies.to_numpy(copy=True)
values -= np.nan_to_num(values.diagonal(), nan=0.0)
np.clip(values, 0.0, None, out=values)
np.fill_diagonal(values, 0.0)
distances = (values + values.T) / 2
print(distances.shape)
```

The resulting matrix has one row and column per dialect, so its shape is
`(5, 5)`. The ten crossed features of one dialect predict the five raw
features of another; every destination column is normalized by the
destination dialect's conditional entropy of predicting itself, negative
excess uncertainties are clipped to zero, the diagonal is zero, and the
two directions are averaged into a symmetric distance. The example
leaves a pair missing when either input is NaN, and joins repeated
readings in a wide cell with spaces.

## Use a built-in dataset

After installing the optional dataset dependencies, replace the simulated
dataset with a built-in dataset:

```python
dataset = sincomp.datasets.get("MCPDict")
data = dataset.data
```

Accessing `.data` may fetch and cache the dataset data. See
[Datasets](datasets.md) for aliases, caching, network requirements, and
dataset attributions.

## Next steps

- Use [Preprocessing](preprocessing.md) to choose row/column orientation
  and aggregation rules.
- Compare the measures in [Similarity](similarity.md).
- Learn the input conventions for estimators in
  [Feature extraction](feature-extraction.md) and
  [Decomposition](decomposition.md).

# Feature extraction

The estimators in `sincomp.feature_extraction` turn string-valued
pronunciation tables into sparse numeric representations. Choose an
estimator based on the entity in each input row:

| Estimator | Row represents | Result |
| --- | --- | --- |
| `PhoneSimilarity` | A dialect | Sparse flattened pairwise similarity features |
| `DialectVectorizer` | A dialect | Concatenated similarity features for selected feature groups |
| `CharacterVectorizer` | A character | Sparse multi-hot encoding of its phone features |

Cells may contain whitespace-separated feature values.

## Similarity features for dialects

`PhoneSimilarity` computes phone similarity vectors for the rows of an
input table. `DialectVectorizer` applies it to selected groups of columns
and concatenates the results. String selectors match column names by
literal substring; sequences and slices select columns by position.

```python
import pandas as pd
from sincomp.feature_extraction import DialectVectorizer

wide_by_dialect = pd.DataFrame(
    [
        ["x", "p", "ph", "∅", "∅", "u", "u", "u", "ə",
         "∅", "∅", "∅", "533", "533", "45"],
        ["ɦ", "ɓ", "ph", "u", "∅ u", "∅", "ɛ", "ɛ", "u",
         "∅", "∅", "∅", "31", "31", "44"],
    ],
    columns=[
        "initial_0024", "initial_0028", "initial_0059",
        "medial_0024", "medial_0028", "medial_0059",
        "nucleus_0024", "nucleus_0028", "nucleus_0059",
        "coda_0024", "coda_0028", "coda_0059",
        "tone_0024", "tone_0028", "tone_0059",
    ],
    index=["08533", "23C57"],
)

dialect_vectors = DialectVectorizer().fit_transform(wide_by_dialect)
```

With the default selectors, the columns are grouped by the substrings
`initial`, `medial`, `nucleus`, `coda`, and `tone`. The output is a CSR
sparse matrix with one row per input dialect.

Use `PhoneSimilarity` directly when a single table of phone features is
already selected:

```python
from sincomp.feature_extraction import PhoneSimilarity

initials = wide_by_dialect[["initial_0024", "initial_0028"]].to_numpy(dtype=object)
initial_similarity = PhoneSimilarity().fit_transform(initials)
```

## Multi-hot character features

`CharacterVectorizer` expects one row per character and one column per
dialect feature. Each column is tokenized independently; observed tokens
become binary features.

```python
import pandas as pd
from sincomp.feature_extraction import CharacterVectorizer

wide_by_character = pd.DataFrame(
    [
        ["x", "∅", "u", "∅", "533", "ɦ", "u", "ɛ", "∅", "31"],
        ["p", "∅", "u", "∅", "533", "ɓ", "∅ u", "ɛ", "∅", "31"],
        ["ph", "u", "ə", "∅", "45", "ph", "∅", "u", "∅", "44"],
    ],
    columns=[
        "08533_initial", "08533_medial", "08533_nucleus",
        "08533_coda", "08533_tone",
        "23C57_initial", "23C57_medial", "23C57_nucleus",
        "23C57_coda", "23C57_tone",
    ],
    index=["0024", "0028", "0059"],
)

character_vectors = CharacterVectorizer().fit_transform(wide_by_character)
```

The output is a sparse multi-hot matrix. Use it as input to
`CharacterEmbedding` when a dense low-dimensional representation is
needed; see [Decomposition](decomposition.md).

## Rule compliance

`DialectCompliance` scores dialects against a table of sound-change
rules. Its input is a wide DataFrame indexed by character IDs with
`(dialect, feature)` MultiIndex columns. Rule rows require `feature`,
`cid1`, and `cid2`; the two `cid` columns hold collections of character
IDs for the rule's two sides. With the default L2 normalization, scores
are cosine similarities in `[0, 1]`.

The rule workflow and a complete example are in [Rules](rules.md).

## API

See [`sincomp.feature_extraction`](../src/sincomp/feature_extraction.py)
for estimator parameters, fitted attributes, and method documentation.

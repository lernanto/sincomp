# Embeddings and decomposition

`sincomp.decomposition` provides estimators for dense representations of
dialects and characters, as well as factorization of wide
dialect-by-feature tables. Choose the method that matches your input:

| Estimator | Input | Method |
| --- | --- | --- |
| `DialectEmbedding` | Sparse phone-similarity vectors, one row per dialect | Truncated SVD |
| `CharacterEmbedding` | Sparse character multi-hot vectors | Truncated SVD |
| `Factorizer` | Wide string table, one row per character | Masked alternating least squares |

## Dialect embeddings

`DialectEmbedding` drops features whose means are outside the configured
range, projects the remaining sparse matrix into an SVD subspace, and
rescales the training embeddings. Its effective dimension is limited by
the number of dialects and input features. It also provides
`inverse_transform()`, which reconstructs the feature vectors and fills
dropped features with their training means.

Phone-similarity vectors can be created with `PhoneSimilarity` or
`DialectVectorizer`. This example uses a small synthetic sparse matrix:

```python
from scipy.sparse import csr_matrix
from sincomp.decomposition import DialectEmbedding

phone_vectors = csr_matrix(
    [
        [1, 0, 1, 0, 1, 0],
        [0, 1, 1, 0, 0, 1],
        [1, 1, 0, 1, 0, 0],
        [0, 0, 0, 1, 1, 1],
    ],
    dtype=float,
)
dialect_vectors = DialectEmbedding(embedding_size=2).fit_transform(
    phone_vectors
)
```

## Character embeddings

`CharacterEmbedding` applies truncated SVD to sparse multi-hot character
vectors. It can reduce the dimensionality of a
`CharacterVectorizer` output:

```python
import pandas as pd
from sincomp.decomposition import CharacterEmbedding
from sincomp.feature_extraction import CharacterVectorizer

wide = pd.DataFrame(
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
character_vectors = CharacterVectorizer().fit_transform(wide)
character_embeddings = CharacterEmbedding(embedding_size=2).fit_transform(
    character_vectors
)
```

## Masked factorization

`Factorizer` decomposes a character-by-feature table into character and
feature-value embeddings using alternating least squares. Each cell can
contain several whitespace-separated values. Empty cells and `NaN` are
missing observations and do not contribute to the loss. For a DataFrame
with `(dialect, feature)` MultiIndex columns, each dialect forms a block
of features.

```python
import pandas as pd
from sincomp.decomposition import Factorizer

wide = pd.DataFrame(
    [
        ["x", "∅", "u", "∅", "533", "ɦ", "u", "ɛ", "∅", "31"],
        ["p", "∅", "u", "∅", "533", "ɓ", "∅ u", "ɛ", "∅", "31"],
        ["ph", "u", "ə", "∅", "45", "ph", "∅", "u", "∅", "44"],
    ],
    columns=pd.MultiIndex.from_tuples(
        [
            ("08533", "initial"), ("08533", "medial"),
            ("08533", "nucleus"), ("08533", "coda"), ("08533", "tone"),
            ("23C57", "initial"), ("23C57", "medial"),
            ("23C57", "nucleus"), ("23C57", "coda"), ("23C57", "tone"),
        ]
    ),
    index=["0024", "0028", "0059"],
)

factorizer = Factorizer(
    n_components=2,
    max_iter=100,
    random_state=0,
)
character_embeddings = factorizer.fit_transform(wide)
```

`Factorizer` supports coverage-based staging, iteration limits,
regularization, and reproducible initialization. Unlike
`FactorizedImputer`, it produces embeddings rather than filling missing
cells.

See [`sincomp.decomposition`](../src/sincomp/decomposition.py) for
estimator parameters, attributes, and methods.

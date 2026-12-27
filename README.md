# SinComp

SinComp is a Python toolkit for processing and comparing Chinese dialect
pronunciation data. It provides dataset loaders, long-to-wide
preprocessing, dialect similarity measures, character alignment,
feature extraction, missing-value imputation, embeddings, and neural
models.

## Installation

SinComp requires Python 3.10 or later.

```shell
python -m pip install sincomp
```

Install optional dependencies for remote datasets or TensorFlow models
when needed:

```shell
python -m pip install "sincomp[datasets,models]"
```

See the [installation guide](docs/installation.md) for all extras and
cache configuration.

## Quick start

After installing, use the example below to load a built-in dataset:

```python
import sincomp.datasets

dataset = sincomp.datasets.get("MCPDict")
data = dataset.data
```

See the [getting-started guide](docs/getting-started.md) for a runnable
walkthrough and the [dataset guide](docs/datasets.md) for the available
datasets.

## User guide

- [Guide index and learning paths](docs/index.md)
- [Command-line interface](docs/cli.md)
- [Concepts and terminology](docs/concepts.md)
- [Installation](docs/installation.md)
- [Getting started](docs/getting-started.md)
- [Datasets and data formats](docs/datasets.md)
- [Preprocessing](docs/preprocessing.md)
- [Dialect similarity](docs/similarity.md)
- [Feature extraction](docs/feature-extraction.md)
- [Sound-change rules](docs/rules.md)
- [Character alignment](docs/alignment.md)
- [Missing-value imputation](docs/imputation.md)
- [Embeddings and decomposition](docs/decomposition.md)
- [Neural models](docs/models.md)

Public API details are documented in the Python docstrings. For command
options and examples, use the built-in help described in the
[CLI guide](docs/cli.md). Plotting is not covered in this guide.

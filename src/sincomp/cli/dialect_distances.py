"""Command-line interface for dialect conditional entropy calculation.

The command computes the directional conditional entropies between the
dialects of a dataset, normalizes every destination column against the
destination dialect's conditional entropy of predicting itself, and
writes the symmetric average to a CSV file.
"""

import argparse
import itertools
import os
from typing import Sequence

import numpy
import pandas

from .. import datasets
from .._internal.auxiliary import intern
from .._internal.dataset import Dataset
from ..metrics import conditional_entropy
from ..preprocessing import _join_values


def build_wide(
    dataset: Dataset,
    features: Sequence[str],
    min_coverage: float,
) -> tuple[pandas.DataFrame, pandas.DataFrame]:
    """Pivot the pair features and the raw features of every dialect.

    The per-dialect views are pivoted into two wide tables by
    vectorized placement, without materializing the long-form table of
    all dialects: one holds the crossed pair features of the source
    dialects and one the raw features of the destination dialects,
    both with one row per character in order of appearance and one
    column group per dialect. Characters recorded by fewer than
    ``min_coverage`` dialects are dropped, and so are the dialects
    recording none of the kept characters.

    Parameters
    ----------
    dataset : Dataset
        The dataset whose per-dialect views provide the features, as
        returned by :func:`sincomp.datasets.get`.
    features : sequence of str
        The raw feature columns to pivot and to cross pairwise.
    min_coverage : float
        Minimum coverage of the dialects required to keep a character:
        a value in (0, 1] is the required fraction of the dialects, a
        larger value the required number, and a non-positive value
        keeps every character.

    Returns
    -------
    source, target : pandas.DataFrame
        The crossed pair features and the raw features of every
        dialect, holding no missing value.
    """

    dialect_ids = list(dataset.dialect_ids)
    pair_names = [
        f"{first}_{second}"
        for first, second in itertools.combinations(features, 2)
    ]

    # count the dialects recording each character for the coverage
    # filter; the views are cached by the dataset, so this pass is
    # cheap and repeated below for the placement
    counts = []
    dialect_count = 0
    for did in dialect_ids:
        view = dataset._get_view(did, ["cid", *features])
        if len(view):
            dialect_count += 1
            # one dialect counts once for a character whatever the
            # number of its samples
            counts.append(
                pandas.Series(
                    1, index=view["cid"].drop_duplicates().to_numpy()
                )
            )

    if not counts:
        raise ValueError(
            f"Dataset {dataset.name!r} contains no dialect records."
        )

    all_cids = pandas.concat(counts)
    kept = all_cids.groupby(level=0).sum()
    if min_coverage > 0:
        if min_coverage <= 1:
            kept = kept / dialect_count
        kept = kept[kept >= min_coverage]

    if kept.empty:
        raise ValueError(
            f"No characters in dataset {dataset.name!r} meet the "
            "minimum coverage."
        )

    # the characters in the order of their first appearance across the
    # dialects map the character IDs of every dialect to the matrix
    # rows, dropping the characters filtered out by the coverage
    kept = kept.reindex(all_cids.index.drop_duplicates()).dropna()
    characters = pandas.Index(kept.index, name="cid")
    codes = []
    dialects = []
    for did in dialect_ids:
        view = dataset._get_view(did, ["cid", *features])
        code = characters.get_indexer(view["cid"].to_numpy(dtype=object))
        if (code >= 0).any():
            codes.append(code)
            dialects.append(did)

    n_features = len(features)
    n_pairs = len(pair_names)
    target = numpy.full(
        (len(characters), len(dialects) * n_features), "", dtype=object
    )
    source = numpy.full(
        (len(characters), len(dialects) * n_pairs), "", dtype=object
    )
    feature_columns = numpy.arange(n_features)
    # the pair values are fresh strings sharing few distinct values,
    # so they are interned through one cache shared by all the pairs
    pair_cache = {}

    for j, did in enumerate(dialects):
        view = dataset._get_view(did, ["cid", *features])
        code = codes[j]
        dup = view["cid"].duplicated(keep=False).to_numpy()

        # the crossed pair values of every sample, interned through one
        # cache shared by all the pairs; the pairs are collapsed after
        # the samples, so the readings of one character join with
        # spaces, a group holding no pair joining to an empty cell
        pairs = pandas.DataFrame({"cid": view["cid"].to_numpy(dtype=object)})
        for k, (first, second) in enumerate(
            itertools.combinations(features, 2)
        ):
            observed = (
                view[first].notna() & view[second].notna()
            ).to_numpy()
            values = pandas.Series(numpy.nan, index=view.index, dtype=object)
            values.loc[observed] = (
                view.loc[observed, first].astype(str).to_numpy(dtype=object)
                + "_"
                + view.loc[observed, second].astype(str).to_numpy(dtype=object)
            )
            pairs[pair_names[k]] = intern(
                values.to_numpy(dtype=object), pair_cache
            )

        # the rare duplicated character IDs of the dialect are
        # collapsed with the same space join as long_to_wide, for the
        # pair features of the source and the raw features of the
        # destination dialects alike
        if dup.any():
            pairs = pandas.concat(
                [
                    pairs.loc[~dup],
                    pairs.loc[dup]
                    .groupby("cid", sort=False, as_index=False)[pair_names]
                    .agg(_join_values),
                ],
                ignore_index=True,
            )
            view = pandas.concat(
                [
                    view.loc[~dup],
                    view.loc[dup]
                    .groupby("cid", sort=False, as_index=False)[features]
                    .agg(_join_values)
                    .fillna(""),
                ],
                ignore_index=True,
            )
            code = characters.get_indexer(
                pairs["cid"].to_numpy(dtype=object)
            )

        # the pair values of the source dialects; missing pairs keep
        # the empty strings the matrix is initialized with
        for k, pair_name in enumerate(pair_names):
            values = pairs[pair_name].to_numpy(dtype=object)
            valid = (code >= 0) & ~pandas.isna(values)
            source[code[valid], j * n_pairs + k] = values[valid]

        # the raw features of the destination dialects, keeping the
        # interned strings of the view columns; the missing ones keep
        # the empty strings the matrix is initialized with
        values = view[features].to_numpy(dtype=object)
        rows, columns = numpy.broadcast_arrays(
            code[:, None], feature_columns + j * n_features
        )
        valid = (rows >= 0) & ~pandas.isna(values)
        target[rows[valid], columns[valid]] = values[valid]

    return (
        pandas.DataFrame(
            source,
            index=characters,
            columns=pandas.MultiIndex.from_product(
                (dialects, pair_names), names=["did", None]
            ),
        ),
        pandas.DataFrame(
            target,
            index=characters,
            columns=pandas.MultiIndex.from_product(
                (dialects, features), names=["did", None]
            ),
        ),
    )


def build_parser() -> argparse.ArgumentParser:
    """Build the dialect distances command-line parser."""

    parser = argparse.ArgumentParser(
        description="Compute the distances between dialects."
    )
    parser.add_argument(
        "--features",
        nargs="+",
        choices=(
            "initial", "medial", "nucleus", "coda", "tone",
            "final", "pronunciation",
        ),
        default=("initial", "medial", "nucleus", "coda", "tone"),
        help=(
            "Raw pronunciation columns used to construct pair features; "
            "defaults to the five segment features."
        ),
    )
    parser.add_argument(
        "--jobs",
        type=int,
        default=0,
        help=(
            "Number of parallel jobs for computing the conditional "
            "entropies (default: 0; a value of 0 or below runs "
            "without parallelism)."
        ),
    )
    parser.add_argument(
        "--min-coverage",
        type=float,
        default=0.1,
        help=(
            "Minimum coverage of the dialects required to keep a character "
            "(default: 0.1; a value in (0, 1] is the required fraction of "
            "the dialects, a larger value the required number of dialects, "
            "and a value of 0 or below disables the filtering)."
        ),
    )
    parser.add_argument(
        "-o",
        "--output",
        help="输出路径，单个结果时为文件名，否则为输出目录",
    )
    parser.add_argument(
        "dataset",
        nargs="*",
        default=("ccr",),
        help="方言数据集名称、数据文件或目录路径",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the dialect distances command-line interface."""

    parser = build_parser()
    args = parser.parse_args(argv)
    if not numpy.isfinite(args.min_coverage):
        parser.error("--min-coverage must be finite.")
    if len(args.features) < 2:
        parser.error("At least two features are required.")
    if len(set(args.features)) != len(args.features):
        parser.error("--features values must be unique.")

    for value in args.dataset:
        try:
            dataset = datasets.get(value)
        except KeyError:
            raise SystemExit(f"unknown dataset: {value}")

        name = dataset.name

        # the crossed features of the source dialects predict the raw
        # features of the destination dialects
        source, target = build_wide(
            dataset, list(args.features), args.min_coverage
        )

        if len(args.dataset) > 1:
            output = os.path.join(
                os.getcwd() if args.output is None else args.output,
                f"{name}_entropy.csv",
            )
        else:
            output = (
                os.path.join(os.getcwd(), f"{name}_entropy.csv")
                if args.output is None
                else args.output
            )

        print(
            f"compute conditional entropies between "
            f"{name} dialects -> {output}"
        )
        os.makedirs(os.path.dirname(output) or ".", exist_ok=True)
        result = conditional_entropy(
            source,
            target,
            n_jobs=args.jobs if args.jobs > 0 else None,
        )

        # every destination column is normalized by the destination
        # dialect's conditional entropy of predicting itself, so a
        # value holds the uncertainty the source dialect adds over
        # self-prediction. An unknown self-entropy leaves its column
        # unnormalized, and predicting better than oneself counts as
        # predicting equally well. The diagonal is zero by definition,
        # whether the self-entropy is known or not.
        values = result.to_numpy(copy=True)
        values -= numpy.nan_to_num(values.diagonal(), nan=0.0)
        numpy.clip(values, 0.0, None, out=values)
        numpy.fill_diagonal(values, 0.0)
        result = pandas.DataFrame(
            values, index=result.index, columns=result.columns
        )
        result = (result + result.T) / 2
        result.to_csv(output, lineterminator="\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

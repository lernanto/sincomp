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
from ..metrics import conditional_entropy
from ..preprocessing import long_to_wide


def _pivot(
    data: pandas.DataFrame,
    features: Sequence[str],
    characters: Sequence[str],
    dialects: Sequence[str],
) -> pandas.DataFrame:
    """Pivot the feature values of every dialect into a wide table.

    The table holds one row per character and one column group per
    dialect, with one column per feature of the dialect.
    """

    # collapse the dialect-character pairs with several samples so the
    # pivot can take the fast built-in aggregation: the rare duplicated
    # pairs join their values with a space, the other rows keep the
    # original strings and share them with the source table; the table
    # is copied only when such duplicates exist
    dup = data.duplicated(subset=["cid", "did"], keep=False)
    if dup.any():
        data = pandas.concat(
            [
                data.loc[~dup],
                data.loc[dup]
                .groupby(["cid", "did"], sort=False, as_index=False)[
                    list(features)
                ]
                .agg(lambda values: " ".join(values.dropna().astype(str))),
            ],
            ignore_index=True,
        )
    wide = long_to_wide(
        data,
        index="cid",
        columns="did",
        values=list(features),
        aggfunc="first",
        # fill the missing combinations during construction and keep
        # the columns whose values are all missing, so the table never
        # holds NaN and never needs a filling copy
        fill_value="",
        dropna=False,
    )
    columns = pandas.MultiIndex.from_product(
        (list(dialects), list(features)),
        names=wide.columns.names,
    )
    characters_index = pandas.Index(list(characters), name=wide.index.name)
    # the pivot already holds the characters and the dialect-feature
    # columns in appearance order; a reindex would copy the whole
    # table, which dominates the memory at thousands of dialects, so
    # only reindex when the pivot dropped rows or columns
    if not wide.index.equals(characters_index):
        wide = wide.reindex(index=list(characters), fill_value="")
    if not wide.columns.equals(columns):
        wide = wide.reindex(columns=columns, fill_value="")
    return wide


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
        data = dataset[["cid", "did", *args.features]]
        if data["did"].nunique() == 0:
            raise ValueError(f"Dataset {name!r} contains no dialect records.")

        # keep the characters recorded by enough of the dialects: a
        # minimum coverage in (0, 1] is the required fraction of the
        # dialects, a larger value the required number of dialects,
        # and a non-positive value keeps every character
        if args.min_coverage > 0:
            counts = data.groupby("cid")["did"].transform("nunique")
            if args.min_coverage <= 1:
                dialect_count = data["did"].nunique()
                counts = counts / dialect_count
            data = data.loc[counts >= args.min_coverage]
        if data.empty:
            raise ValueError(
                f"No characters in dataset {name!r} meet the minimum coverage."
            )

        characters = data["cid"].drop_duplicates()
        dialects = data["did"].drop_duplicates()

        # cross the raw features pairwise; the pair values are fresh
        # strings sharing few distinct values, so they are interned
        # through one cache shared by all the pair features
        pair_names = []
        pair_cache = {}
        for first, second in itertools.combinations(args.features, 2):
            pair_name = f"{first}_{second}"
            observed = data[first].notna() & data[second].notna()
            values = pandas.Series(numpy.nan, index=data.index, dtype=object)
            values.loc[observed] = (
                data.loc[observed, first].astype(str)
                + "_"
                + data.loc[observed, second].astype(str)
            )
            data[pair_name] = intern(
                values.to_numpy(dtype=object), pair_cache
            )
            pair_names.append(pair_name)

        # the crossed features of the source dialects predict the raw
        # features of the destination dialects
        source = _pivot(data, pair_names, characters, dialects)
        # release the pair columns before building the target pivot
        data.drop(columns=pair_names, inplace=True)
        target = _pivot(data, args.features, characters, dialects)
        del data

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

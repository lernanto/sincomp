"""Command-line interface for dialect distance calculation."""

import argparse
import os
from typing import Sequence

from .. import datasets
from ..metrics import dialect_distances
from ..preprocessing import long_to_wide


def build_parser() -> argparse.ArgumentParser:
    """Build the similarity command-line parser."""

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
            "Pronunciation features to compute the distances from, "
            "one column per feature in the dialect data; defaults to "
            "the five segment features."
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
    """Run the similarity command-line interface."""

    args = build_parser().parse_args(argv)

    for value in args.dataset:
        try:
            data = datasets.get(value)
        except KeyError:
            raise SystemExit(f"unknown dataset: {value}")

        name = data.name
        # only the columns read by the pivot are accessed, so the raw
        # data is loaded and the view columns joined for them alone
        data = data[["cid", "did", *args.features]]
        data = long_to_wide(
            data,
            index="cid",
            columns="did",
            values=args.features,
            aggfunc="first",
        ).fillna("")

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
            f"compute entropy distances between "
            f"{name} dialects -> {output}"
        )
        os.makedirs(os.path.dirname(output) or ".", exist_ok=True)
        result = dialect_distances(data, metric="entropy", n_jobs=4)
        result.to_csv(output, lineterminator="\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

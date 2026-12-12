"""Command-line interface for rule compliance comparison."""

import argparse
import logging
from typing import Sequence

import sklearn.preprocessing

from .. import datasets
from ..feature_extraction import DialectCompliance
from ..preprocessing import long_to_wide
from .utils import load_rules

logger = logging.getLogger(__name__)


def build_parser() -> argparse.ArgumentParser:
    """Build the rule comparison command-line parser."""

    parser = argparse.ArgumentParser(description="计算方言数据对语音规则的符合度")
    parser.add_argument("-l", "--log-level", default="WARNING", help="日志级别")
    parser.add_argument("-r", "--rule-file", default="rules.json", help="语音规则文件")
    parser.add_argument(
        "-n", "--norm", type=int, default=2, help="把规则符合度归一化到 [0, 1]"
    )
    parser.add_argument("dataset", help="指定输入方言数据集")
    parser.add_argument("output", nargs="?", help="输出文件名")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the rule comparison command-line interface."""

    args = build_parser().parse_args(argv)
    logger.setLevel(getattr(logging, args.log_level.upper()))

    dataset = datasets.get(args.dataset)
    if dataset is None:
        raise SystemExit(f"unknown dataset: {args.dataset}")

    output = (
        f"{dataset.name}_compliance_l{args.norm}.csv"
        if args.output is None
        else args.output
    )
    rules = load_rules(args.rule_file)
    encoder = sklearn.preprocessing.LabelEncoder()
    rules["feature_id"] = encoder.fit_transform(rules["feature"])

    # only the pivoted columns are accessed, so the raw data of a lazy
    # dataset is loaded and its view columns joined for them alone
    features = encoder.classes_.tolist()
    try:
        data = dataset[["did", "cid", *features]]
    except KeyError:
        data = dataset[["did", "character", *features]] \
            .rename(columns={"character": "cid"}) \
            .dropna(subset="cid")
    data = long_to_wide(
        data,
        index="cid",
        columns="did",
        values=encoder.classes_,
        aggfunc=lambda values: " ".join(values.dropna()),
    )

    result = DialectCompliance(
        rules, norm=args.norm if args.norm > 0 else None
    ).fit_transform(data)
    result.insert(0, "dataset", dataset.name)
    result.insert(1, "did", result.index)
    result.to_csv(output, index=False, encoding="utf-8", lineterminator="\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

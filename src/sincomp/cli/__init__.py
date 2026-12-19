"""Command-line interfaces for SinComp.

The ``sincomp`` command is the only supported way to run the CLI: it is
generated from the ``sincomp = "sincomp.cli:main"`` entry point in
``pyproject.toml``. :func:`main` exists solely as that console-script
entry point and is not part of the programmatic API; callers should
import the domain subcommand modules (``sincomp.cli.align`` etc.)
directly instead.
"""

import argparse
import sys
from typing import Sequence


def build_parser() -> argparse.ArgumentParser:
    """Build the human-friendly top-level command parser."""

    parser = argparse.ArgumentParser(description="汉语方言数据处理与比较工具")
    commands = parser.add_subparsers(dest="command")
    commands.add_parser("align", help="对齐方言数据集")
    commands.add_parser("compare", help="计算语音规则符合度")
    commands.add_parser("classifier", help="训练方言分类模型")
    commands.add_parser("reconstruct", help="重建原始方言音类")
    commands.add_parser(
        "dialect-distances",
        help="Compute the distances between dialects."
    )
    commands.add_parser("dataset", help="查看方言数据集")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point of the ``sincomp`` console script.

    Dispatches a human-friendly command to its domain CLI. This function
    is not a programmatic API; invoke the ``sincomp`` command, or import
    the domain subcommand modules directly.

    Parameters
    ----------
    argv : sequence of str or None, default=None
        Command-line arguments to dispatch; the system arguments are
        used when None. Non-None values are accepted for testability.

    Returns
    -------
    exit_code : int
        The process exit code, 0 on success.
    """

    if argv is None:
        argv = sys.argv[1:]

    parser = build_parser()
    if not argv or argv[0] in {"-h", "--help"}:
        parser.print_help()
        return 0

    command = argv[0]
    arguments = list(argv[1:])
    if command == "align":
        from . import align

        if len(arguments) > 0 and arguments[0] == "evaluate":
            return align.main(["evaluate", "--format", "text", *arguments[1:]])
        return align.main(["align", *arguments])
    if command == "compare":
        from . import compare

        return compare.main(arguments)
    if command == "classifier":
        from . import classifier

        return classifier.main(arguments)
    if command == "reconstruct":
        from . import reconstruct

        return reconstruct.main(arguments)
    if command == "dialect-distances":
        from . import dialect_distances

        return dialect_distances.main(arguments)
    if command == "dataset":
        from . import dataset

        if len(arguments) > 0 and arguments[0] in {"list", "dialects", "query"}:
            arguments = [arguments[0], "--format", "text", *arguments[1:]]
        return dataset.main(arguments)

    parser.error(f"invalid choice: {command!r}")
    return 2

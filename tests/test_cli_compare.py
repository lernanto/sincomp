# -*- coding: utf-8 -*-

"""Tests for the compare CLI (:mod:`sincomp.cli.compare`).

The tests verify the computation of the rule compliance scores from a
local dataset directory and a rule file: the output CSV columns, the
normalization option, and the rejection of an unknown dataset.
"""

__author__ = "黄艺华 <lernanto@foxmail.com>"

import os
import unittest

import pandas

from sincomp.cli import compare as compare_cli

from common import mock_cache_dir, mock_data_dir, mock_dataset_dir, patch, unpatch


class TestCompareCli(unittest.TestCase):
    """Test the rule compliance command."""

    def setUp(self):
        super().setUp()

        # the mock dataset directory lives in the virtual file system
        # mounted by patch
        self.patchers = patch()
        self.addCleanup(unpatch, self.patchers)

        # the compare command writes into an existing directory,
        # prepare it inside the virtual file system
        os.makedirs(os.path.join(mock_cache_dir, "compare"), exist_ok=True)

    def test_writes_compliance_csv(self):
        # the report holds one row per dialect with the compliance of
        # every rule; the output file is a positional argument
        output = os.path.join(mock_cache_dir, "compare", "compliance.csv")
        self.assertEqual(
            compare_cli.main([
                "-r", os.path.join(mock_data_dir, "rules.json"),
                os.path.join(mock_dataset_dir, "custom_dataset1"),
                output,
            ]),
            0,
        )

        result = pandas.read_csv(output, index_col="did")
        self.assertGreater(len(result), 0)
        self.assertEqual(
            list(result.columns),
            ["dataset", "r1", "r2", "r3", "r4", "r5", "r6", "r7"],
        )
        for rule in result.columns[1:]:
            self.assertTrue((result[rule] >= 0).all())
            self.assertTrue((result[rule] <= 1).all())

    def test_norm_zero_disables_normalization(self):
        # a non-positive norm leaves the raw compliance scores
        output = os.path.join(mock_cache_dir, "compare", "raw_compliance.csv")
        self.assertEqual(
            compare_cli.main([
                "-r", os.path.join(mock_data_dir, "rules.json"),
                "-n", "0",
                os.path.join(mock_dataset_dir, "custom_dataset1"),
                output,
            ]),
            0,
        )
        self.assertTrue(os.path.isfile(output))

    def test_unknown_dataset_exits(self):
        # an unregistered dataset name without a local path stops the
        # command
        with self.assertRaises(SystemExit):
            compare_cli.main(["no_such_dataset"])


if __name__ == "__main__":
    unittest.main()

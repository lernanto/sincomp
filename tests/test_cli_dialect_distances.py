# -*- coding: utf-8 -*-

"""Tests for the dialect distances CLI
(:mod:`sincomp.cli.dialect_distances`).

The tests verify the computation of the pairwise dialect distances
from a local dataset directory: the output file naming, the selection
of the pronunciation features, and the creation of the output parent
directories.
"""

__author__ = "黄艺华 <lernanto@foxmail.com>"

import os
import unittest

import pandas

from sincomp.cli import dialect_distances as dialect_distances_cli

from common import mock_cache_dir, mock_dataset_dir, patch, unpatch


class TestDialectDistancesCli(unittest.TestCase):
    """Test the dialect distance computation command."""

    def setUp(self):
        super().setUp()

        # the mock dataset directory lives in the virtual file system
        # mounted by patch
        self.patchers = patch()
        self.addCleanup(unpatch, self.patchers)

    def test_creates_output_parent_directories(self):
        # the output parent directories are created when missing
        output = os.path.join(
            mock_cache_dir, "similarity", "nested", "output.csv"
        )
        self.assertEqual(
            dialect_distances_cli.main([
                "-o", output,
                os.path.join(mock_dataset_dir, "custom_dataset1"),
            ]),
            0,
        )
        self.assertTrue(os.path.isfile(output))

    def test_writes_output_file(self):
        # the distance matrix is written to the given output file
        output = os.path.join(
            mock_cache_dir, "similarity", "methods", "entropy.csv"
        )
        self.assertEqual(
            dialect_distances_cli.main([
                "-o", output, os.path.join(mock_dataset_dir, "custom_dataset1"),
            ]),
            0,
        )
        result = pandas.read_csv(output, index_col=0)
        # the distance matrix is square over the dialects
        self.assertEqual(result.shape[0], result.shape[1])
        self.assertGreater(len(result), 0)

    def test_features_option_selects_columns(self):
        # a subset of the pronunciation features can be selected for
        # the distance computation
        output = os.path.join(mock_cache_dir, "similarity", "features.csv")
        self.assertEqual(
            dialect_distances_cli.main([
                "--features", "initial", "tone",
                "-o", output,
                os.path.join(mock_dataset_dir, "custom_dataset1"),
            ]),
            0,
        )
        self.assertTrue(os.path.isfile(output))
        result = pandas.read_csv(output, index_col=0)
        self.assertEqual(result.shape[0], result.shape[1])
        self.assertGreater(len(result), 0)


if __name__ == "__main__":
    unittest.main()

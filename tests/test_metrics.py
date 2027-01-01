# -*- coding: utf-8 -*-

"""Tests for the directional metrics in :mod:`sincomp.metrics`."""

__author__ = "黄艺华 <lernanto@foxmail.com>"


import unittest

import numpy
import pandas

from sincomp import metrics
from sincomp._internal import similarity

from common import make_wide


class TestMetrics(unittest.TestCase):
    """Test that the public metrics directly expose directional results."""

    def setUp(self):
        super().setUp()
        self.wide = make_wide()

    def test_chi2_similarity_passes_through(self):
        data = self.wide.loc[
            :, pandas.IndexSlice[:, ["initial", "tone"]]
        ].to_numpy(dtype=object)
        numpy.testing.assert_array_equal(
            metrics.chi2_similarity(data, n_features=2),
            similarity.chi2(data, n_features=2),
        )

    def test_conditional_entropy_is_directional(self):
        # the initial of one dialect and the tone of another dialect
        # predict each other differently
        table = self.wide.loc[:, pandas.IndexSlice[:, ["initial", "tone"]]]
        initial = table.loc[:, ("08533", "initial")]
        tone = table.loc[:, ("23C57", "tone")]
        forward = metrics.conditional_entropy(
            initial.to_numpy(dtype=object)[:, None],
            tone.to_numpy(dtype=object)[:, None],
            n_features=1,
            n_targets=1,
        )
        backward = metrics.conditional_entropy(
            tone.to_numpy(dtype=object)[:, None],
            initial.to_numpy(dtype=object)[:, None],
            n_features=1,
            n_targets=1,
        )

        numpy.testing.assert_array_equal(
            forward,
            similarity.conditional_entropy(
                initial.to_numpy(dtype=object)[:, None],
                tone.to_numpy(dtype=object)[:, None],
                n_features=1,
                n_targets=1,
            ),
        )
        self.assertNotAlmostEqual(float(forward[0, 0]), float(backward[0, 0]))

    def test_parallel_matches_sequential(self):
        data = self.wide.loc[
            :, pandas.IndexSlice[:, ["initial", "tone"]]
        ].to_numpy(dtype=object)
        numpy.testing.assert_array_equal(
            metrics.conditional_entropy(data, n_features=2, n_jobs=2),
            metrics.conditional_entropy(data, n_features=2),
        )

    def test_dataframe_input_preserves_dialect_labels(self):
        table = self.wide.loc[:, pandas.IndexSlice[:, ["initial", "tone"]]]
        result = metrics.conditional_entropy(table)
        dialects = (
            self.wide.columns.get_level_values(0).drop_duplicates().tolist()
        )
        self.assertListEqual(result.index.tolist(), dialects)
        self.assertListEqual(result.columns.tolist(), dialects)

    def test_dataframe_self_comparison_infers_feature_counts(self):
        # the feature counts of a DataFrame are inferred from its column
        # groups, also when the table is compared with itself
        table = self.wide.loc[:, pandas.IndexSlice[:, ["initial", "tone"]]]
        result = metrics.conditional_entropy(table)
        numpy.testing.assert_allclose(
            result.to_numpy(),
            metrics.conditional_entropy(
                table.to_numpy(dtype=object), n_features=2,
            ),
        )

    def test_array_destination_requires_n_targets(self):
        # the target feature count cannot be inferred from an array
        data = self.wide.loc[
            :, pandas.IndexSlice[:, ["initial", "tone"]]
        ].to_numpy(dtype=object)
        with self.assertRaisesRegex(ValueError, "n_targets is required"):
            metrics.conditional_entropy(data, data, n_features=2)

    def test_destination_frame_feature_count_takes_precedence(self):
        # the column groups of the destination frame decide the target
        # feature count, even when it differs from the given n_targets
        data = self.wide.loc[
            :, pandas.IndexSlice[:, ["initial", "tone"]]
        ].to_numpy(dtype=object)
        table = self.wide.loc[:, pandas.IndexSlice[:, ["initial", "tone"]]]
        result = metrics.conditional_entropy(
            data, table, n_features=2, n_targets=1)
        numpy.testing.assert_allclose(
            result.to_numpy(),
            metrics.conditional_entropy(
                data, table, n_features=2, n_targets=2,
            ).to_numpy(),
        )

    def test_source_and_target_feature_counts_are_independent(self):
        # the two tables need not hold the same number of feature
        # columns per dialect
        data = self.wide.loc[
            :, pandas.IndexSlice[:, ["initial", "tone"]]
        ].to_numpy(dtype=object)
        dest = self.wide.loc[
            :, pandas.IndexSlice[:, ["initial"]]
        ].to_numpy(dtype=object)
        result = metrics.conditional_entropy(
            data, dest, n_features=2, n_targets=1)
        dialects = self.wide.columns.get_level_values(0).nunique()
        self.assertEqual(result.shape, (dialects, dialects))


if __name__ == "__main__":
    unittest.main()

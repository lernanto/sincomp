# -*- coding: utf-8 -*-

"""Tests for :mod:`sincomp._internal.similarity`."""

__author__ = "黄艺华 <lernanto@foxmail.com>"


import unittest

import numpy
import pandas

from sincomp._internal import similarity

from common import make_long, make_wide


class TestSimilarity(unittest.TestCase):
    """Test sparse feature encoding and pairwise similarity measures."""

    def setUp(self):
        super().setUp()
        self.long = make_long()
        self.wide = make_wide()

    def test_chi2(self):
        data = self.wide.loc[:, pandas.IndexSlice[:, ["initial", "tone"]]]
        result = similarity.chi2(data)
        # the directional chi2 score is not symmetric in general
        expected = numpy.array(
            [
                [5.709233, 1.368272],
                [1.534372, 8.411652],
            ]
        )
        numpy.testing.assert_allclose(result.to_numpy(), expected, atol=1e-5)

    def test_chi2_asymmetric_source_and_destination(self):
        # the initial and the final of the source dialects are compared
        # with the medial, the nucleus and the coda of the destination
        # dialects
        src = self.wide.loc[:, pandas.IndexSlice[:, ["initial", "final"]]]
        dest = self.wide.loc[
            :, pandas.IndexSlice[:, ["medial", "nucleus", "coda"]]
        ]
        result = similarity.chi2(src, dest)
        expected = numpy.array(
            [
                [0.593672, 0.502901],
                [1.698889, 1.201984],
            ]
        )
        numpy.testing.assert_allclose(result.to_numpy(), expected, atol=1e-5)

    def test_conditional_entropy(self):
        data = self.wide.loc[:, pandas.IndexSlice[:, ["initial", "tone"]]]
        result = similarity.conditional_entropy(data)
        expected = numpy.array(
            [
                [0.126846, 0.485203],
                [1.785580, 0.102242],
            ]
        )
        numpy.testing.assert_allclose(result.to_numpy(), expected, atol=1e-5)

    def test_conditional_entropy_asymmetric_source_and_destination(self):
        # the initial and the final of the source dialects predict the
        # medial, the nucleus and the coda of the destination dialects
        src = self.wide.loc[:, pandas.IndexSlice[:, ["initial", "final"]]]
        dest = self.wide.loc[
            :, pandas.IndexSlice[:, ["medial", "nucleus", "coda"]]
        ]
        result = similarity.conditional_entropy(src, dest)
        expected = numpy.array(
            [
                [1.009650, 1.174442],
                [0.237970, 0.233101],
            ]
        )
        numpy.testing.assert_allclose(result.to_numpy(), expected, atol=1e-5)

    def test_feature_tokens_are_binary_and_l1_normalized(self):
        readings = self.long.loc[
            (self.long["did"] == "23C57") & (self.long["cid"] == "0028")
        ]
        multi_value = " ".join(readings["medial"])
        encoded, _ = similarity.encode_features(
            numpy.array([[multi_value]], dtype=object)
        )
        self.assertEqual(encoded.nnz, 2)
        numpy.testing.assert_allclose(encoded.data, [0.5, 0.5])

        repeated_value = " ".join(readings["initial"])
        encoded, _ = similarity.encode_features(
            numpy.array([[repeated_value]], dtype=object)
        )
        self.assertEqual(encoded.nnz, 1)
        numpy.testing.assert_allclose(encoded.data, [1.0])

    def test_encode_features_rejects_non_2d_input(self):
        # the feature table must be two-dimensional
        with self.assertRaisesRegex(ValueError, "two-dimensional"):
            similarity.encode_features(numpy.array(["p", "t"], dtype=object))

    def test_encode_features_rejects_non_string_values(self):
        # every feature value must be a string
        data = self.wide.loc[
            :, pandas.IndexSlice[:, ["initial", "tone"]]
        ].to_numpy(dtype=object)
        data[0, 0] = 533
        with self.assertRaisesRegex(TypeError, "must be a string"):
            similarity.encode_features(data)

    def test_block_and_parallel_results_match(self):
        data = self.wide.loc[:, pandas.IndexSlice[:, ["initial", "tone"]]]
        whole = similarity.conditional_entropy(data, n_features=2)
        for blocksize in ((1, 1), (2, 2)):
            numpy.testing.assert_allclose(
                similarity.conditional_entropy(
                    data,
                    n_features=2,
                    blocksize=blocksize,
                ),
                whole,
                rtol=1e-6,
                atol=1e-6,
            )
        numpy.testing.assert_allclose(
            similarity.conditional_entropy(data, n_features=2, n_jobs=2),
            whole,
            rtol=1e-6,
            atol=1e-6,
        )

    def test_empty_feature_blocks_are_zero_and_finite(self):
        data = numpy.full((3, 4), "", dtype=object)
        numpy.testing.assert_array_equal(
            similarity.chi2(data, n_features=2),
            numpy.zeros((2, 2)),
        )
        numpy.testing.assert_array_equal(
            similarity.conditional_entropy(data, n_features=2),
            numpy.zeros((2, 2)),
        )

    def test_missing_source_feature_is_ignored(self):
        # a dialect without any value of a feature cannot score that
        # feature, so its other features alone decide its scores
        dialects = ("08533", "23C57")
        data = numpy.column_stack([
            self.wide[(did, feat)].to_numpy(dtype=object)
            for did in dialects
            for feat in ("initial", "tone")
        ])
        data[:, 0] = ""
        for measure in (similarity.chi2, similarity.conditional_entropy):
            with self.subTest(measure=measure.__name__):
                result = measure(data, n_features=2)
                self.assertTrue(numpy.isfinite(result).all())
                # the same destination features, but the tone alone as
                # the source feature
                expected = measure(
                    data[:, (1, 3)], data, n_features=1, n_targets=2,
                )
                numpy.testing.assert_allclose(result[0], expected[0])

    def test_zero_cooccurrence_scores_nan(self):
        # features with values but without any co-occurring character
        # cannot be scored and yield NaN
        src = numpy.array([["p"], ["t"], [""], [""]], dtype=object)
        dest = numpy.array([[""], [""], ["a"], ["b"]], dtype=object)
        for measure in (similarity.chi2, similarity.conditional_entropy):
            with self.subTest(measure=measure.__name__):
                result = measure(src, dest, n_features=1, n_targets=1)
                self.assertTrue(numpy.isnan(result).all())

    def test_empty_destination_feature_contributes_zero(self):
        # a destination feature without any value has no uncertainty to
        # predict and contributes 0
        src = numpy.array([["p"], ["t"], [""], [""]], dtype=object)
        dest = numpy.full((4, 1), "", dtype=object)
        for measure in (similarity.chi2, similarity.conditional_entropy):
            with self.subTest(measure=measure.__name__):
                result = measure(src, dest, n_features=1, n_targets=1)
                numpy.testing.assert_array_equal(result, numpy.zeros((1, 1)))

    def test_nan_input_is_rejected(self):
        data = self.wide.loc[
            :, pandas.IndexSlice[:, ["initial", "tone"]]
        ].to_numpy(dtype=object).copy()
        data[0, 0] = numpy.nan
        with self.assertRaisesRegex(ValueError, "must not contain missing"):
            similarity.conditional_entropy(data, n_features=2)

    def test_dataframe_preserves_dialect_labels(self):
        data = self.wide.loc[:, pandas.IndexSlice[:, ["initial", "tone"]]]
        result = similarity.conditional_entropy(data)
        self.assertListEqual(result.index.tolist(), ["08533", "23C57"])
        self.assertListEqual(
            result.columns.tolist(),
            ["08533", "23C57"],
        )

    def test_dataframe_self_comparison_matches_the_array_path(self):
        # the feature counts of a DataFrame are inferred from its column
        # groups, also when the table is compared with itself
        data = self.wide.loc[:, pandas.IndexSlice[:, ["initial", "tone"]]]
        numpy.testing.assert_allclose(
            similarity.conditional_entropy(data).to_numpy(),
            similarity.conditional_entropy(
                data.to_numpy(dtype=object), n_features=2,
            ),
        )

    def test_array_destination_requires_n_targets(self):
        # the target feature count cannot be inferred from an array
        data = self.wide.loc[
            :, pandas.IndexSlice[:, ["initial", "tone"]]
        ].to_numpy(dtype=object)
        with self.assertRaisesRegex(ValueError, "n_targets is required"):
            similarity.conditional_entropy(
                data,
                data,
                n_features=2,
            )

    def test_row_count_mismatch_is_rejected(self):
        # the source and the destination tables must refer to the same
        # characters
        src = self.wide.loc[:, pandas.IndexSlice[:, ["initial", "tone"]]]
        dest = src.iloc[:-1]
        for measure in (similarity.chi2, similarity.conditional_entropy):
            with self.subTest(measure=measure.__name__):
                with self.assertRaisesRegex(
                    ValueError, "same number of rows"
                ):
                    measure(src, dest)

    def test_feature_count_must_divide_columns(self):
        # a feature count that does not divide the table columns, or is
        # not positive, is rejected
        data = self.wide.loc[
            :, pandas.IndexSlice[:, ["initial", "tone"]]
        ].to_numpy(dtype=object)
        for measure in (similarity.chi2, similarity.conditional_entropy):
            for n_features in (3, 0):
                with self.subTest(
                    measure=measure.__name__, n_features=n_features
                ):
                    with self.assertRaisesRegex(ValueError, "divide"):
                        measure(data, n_features=n_features)
            for n_targets in (3, 0):
                with self.subTest(
                    measure=measure.__name__, n_targets=n_targets
                ):
                    with self.assertRaisesRegex(ValueError, "divide"):
                        measure(data, data, n_features=2, n_targets=n_targets)

    def test_destination_frame_feature_count_takes_precedence(self):
        # the column groups of the destination frame decide the target
        # feature count, even when it differs from the given n_targets
        data = self.wide.loc[:, pandas.IndexSlice[:, ["initial", "tone"]]]
        result = similarity.conditional_entropy(data, data, n_targets=1)
        self.assertEqual(result.shape, (2, 2))
        numpy.testing.assert_allclose(
            result.to_numpy(),
            similarity.conditional_entropy(data, data, n_targets=2).to_numpy(),
        )

    def test_source_and_target_feature_counts_are_independent(self):
        # the two tables need not hold the same number of feature
        # columns per dialect
        src = self.wide.loc[
            :, pandas.IndexSlice[:, ["initial", "tone"]]
        ].to_numpy(dtype=object)
        dest = self.wide.loc[
            :, pandas.IndexSlice[:, ["initial"]]
        ].to_numpy(dtype=object)
        result = similarity.conditional_entropy(
            src, dest, n_features=2, n_targets=1
        )
        dialects = self.wide.columns.get_level_values(0).nunique()
        self.assertEqual(result.shape, (dialects, dialects))


if __name__ == "__main__":
    unittest.main()

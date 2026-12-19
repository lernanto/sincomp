# -*- coding: utf-8 -*-

"""Tests for the similarity and distance metrics of ``sincomp.metrics``."""

__author__ = "黄艺华 <lernanto@foxmail.com>"


import unittest

import numpy
import pandas

from sincomp import metrics
from sincomp._internal import similarity

from common import make_wide


class TestDialectChi2Similarity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.data = (
            make_wide().loc[
                :,
                pandas.IndexSlice[
                    :,
                    ["initial", "medial", "nucleus", "coda", "tone"],
                ],
            ]
            .to_numpy(dtype=object)
        )

    def test_delegates_to_chi2(self):
        # the mock wide table holds 5 features per dialect; the ndarray
        # input cannot infer the feature number, so it is given here;
        # the metrics layer symmetrizes the result, so compare loosely
        numpy.testing.assert_array_almost_equal(
            metrics.dialect_chi2_similarity(self.data, n_features=5),
            similarity.chi2(self.data, feature_num=5),
        )

    def test_parallel_matches_sequential(self):
        numpy.testing.assert_array_equal(
            metrics.dialect_chi2_similarity(
                self.data, n_features=5, n_jobs=2),
            metrics.dialect_chi2_similarity(self.data, n_features=5),
        )

    def test_result_is_symmetric(self):
        # the self-comparison similarity is a square matrix, exactly
        # symmetric since the metrics layer averages the raw chi-square
        # matrix with its transpose
        result = metrics.dialect_chi2_similarity(self.data, n_features=5)
        n = self.data.shape[1] // 5
        self.assertEqual(result.shape, (n, n))
        numpy.testing.assert_array_equal(result, result.T)

    def test_cross_set_averages_swapped_comparison(self):
        # comparing two different dialect sets averages the result with
        # the transposed result of the comparison in the other
        # direction, so it does not depend on the order of the tables
        src = self.data
        dest = self.data[:, 5:]
        sim = similarity.chi2(src, dest, feature_num=5)
        swapped = similarity.chi2(dest, src, feature_num=5)
        numpy.testing.assert_array_almost_equal(
            metrics.dialect_chi2_similarity(src, dest, n_features=5),
            (sim + swapped.T) * 0.5,
        )


class TestDialectDistances(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.wide = make_wide().loc[
            :,
            pandas.IndexSlice[
                :,
                ["initial", "medial", "nucleus", "coda", "tone"],
            ],
        ]
        cls.data = cls.wide.to_numpy(dtype=object)

    def test_entropy_is_symmetrized_entropy(self):
        ent = similarity.entropy(self.data, feature_num=5)
        numpy.testing.assert_array_equal(
            metrics.dialect_distances(
                self.data, metric="entropy", n_features=5),
            (ent + ent.T) * 0.5,
        )

    def test_entropy_distance_is_symmetric(self):
        # the self-comparison distance is a square matrix, exactly
        # symmetric since it averages the two directional entropies
        dist = metrics.dialect_distances(
            self.data, metric="entropy", n_features=5)
        n = self.data.shape[1] // 5
        self.assertEqual(dist.shape, (n, n))
        numpy.testing.assert_array_equal(dist, dist.T)

    def test_cross_set_averages_swapped_comparison(self):
        # comparing two different dialect sets averages the result with
        # the transposed result of the comparison in the other
        # direction, so it does not depend on the order of the tables
        src = self.data
        dest = self.data[:, 5:]
        ent = similarity.entropy(src, dest, feature_num=5)
        swapped = similarity.entropy(dest, src, feature_num=5)
        numpy.testing.assert_array_almost_equal(
            metrics.dialect_distances(
                src, dest, metric="entropy", n_features=5),
            (ent + swapped.T) * 0.5,
        )

    def test_invalid_metric(self):
        with self.assertRaises(ValueError):
            metrics.dialect_distances(self.data, metric="cosine")
        # the chi-square measure has no distance interpretation for
        # dialect sets of different sizes and is not supported yet
        with self.assertRaises(ValueError):
            metrics.dialect_distances(self.data, metric="chi2")

    def test_default_metric_is_entropy(self):
        numpy.testing.assert_array_equal(
            metrics.dialect_distances(self.data, n_features=5),
            metrics.dialect_distances(
                self.data, metric="entropy", n_features=5),
        )

    def test_frame_input_preserves_dialect_labels(self):
        result = metrics.dialect_distances(self.wide, metric="entropy")
        labels = (
            self.wide.columns.get_level_values(0).drop_duplicates().tolist()
        )
        self.assertListEqual(result.index.tolist(), labels)
        self.assertListEqual(result.columns.tolist(), labels)


if __name__ == "__main__":
    unittest.main()

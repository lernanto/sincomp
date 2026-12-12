# -*- coding: utf-8 -*-

"""Tests for the dialect similarity dispatcher ``dialect_similarities``."""

__author__ = "黄艺华 <lernanto@foxmail.com>"


import unittest

import numpy
import pandas

from sincomp import metrics
from sincomp._internal import similarity

from common import make_wide


class TestDialectSimilarities(unittest.TestCase):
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
        # input cannot infer the feature number, so it is given here
        numpy.testing.assert_array_equal(
            metrics.dialect_similarities(
                self.data, metric="chi2", feature_num=5),
            similarity.chi2(self.data, feature_num=5),
        )

    def test_delegates_to_entropy(self):
        numpy.testing.assert_array_equal(
            metrics.dialect_similarities(
                self.data, metric="entropy", feature_num=5),
            similarity.entropy(self.data, feature_num=5),
        )

    def test_parallel_matches_sequential(self):
        numpy.testing.assert_array_equal(
            metrics.dialect_similarities(
                self.data, metric="chi2", feature_num=5, n_jobs=2),
            metrics.dialect_similarities(
                self.data, metric="chi2", feature_num=5),
        )

    def test_invalid_metric(self):
        with self.assertRaises(ValueError):
            metrics.dialect_similarities(self.data, metric="cosine")

    def test_src_dest(self):
        sim = metrics.dialect_similarities(
            self.data[:, 5:], self.data, metric="entropy", feature_num=5
        )
        self.assertEqual(
            sim.shape,
            (self.data.shape[1] // 5 - 1, self.data.shape[1] // 5)
        )


if __name__ == "__main__":
    unittest.main()

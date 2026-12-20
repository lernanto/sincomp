# -*- coding: utf-8 -*-

"""Tests for :mod:`sincomp._internal.similarity`.

The tests verify the shape and the finiteness of the chi-square and
entropy similarity matrices computed from a fixed wide feature table.
"""

__author__ = "黄艺华 <lernanto@foxmail.com>"


import unittest

import numpy
import pandas

from sincomp._internal import similarity

from common import make_wide


class TestSimilarity(unittest.TestCase):
    """Test the pairwise dialect similarity measures."""

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.data = make_wide().loc[
            :,
            pandas.IndexSlice[
                :,
                ["initial", "medial", "nucleus", "coda", "tone"],
            ],
        ]

    def test_chi2(self):
        # the similarity matrix is square over the dialects and finite
        sim = similarity.chi2(self.data)
        self.assertEqual(sim.shape, (self.data.columns.levels[0].shape[0],) * 2)
        self.assertTrue(numpy.all(numpy.isfinite(sim)))

    def test_entropy(self):
        sim = similarity.entropy(self.data)
        self.assertEqual(sim.shape, (self.data.columns.levels[0].shape[0],) * 2)
        self.assertTrue(numpy.all(numpy.isfinite(sim)))

    def test_block(self):
        # the blockwise computation must agree with the whole
        # computation: the block loop used to bound the source side by
        # the raw table width instead of the number of the crossed
        # encoded features, so the blocks beyond that bound were never
        # computed and their cells stayed at their initial values
        data = numpy.tile(self.data.to_numpy(dtype=object), (1, 4))
        whole = similarity.entropy(data, feature_num=5)
        for blocksize in ((4, 4), (5, 5)):
            numpy.testing.assert_allclose(
                similarity.entropy(
                    data, feature_num=5, blocksize=blocksize),
                whole,
                rtol=1e-6,
                atol=1e-6,
            )

    def test_parallel(self):
        data = numpy.tile(self.data.to_numpy(dtype=object), (1, 4))
        whole = similarity.entropy(data, feature_num=5)
        numpy.testing.assert_allclose(
            similarity.entropy(data, feature_num=5, parallel=2),
            whole,
            rtol=1e-6,
            atol=1e-6,
        )


if __name__ == "__main__":
    unittest.main()

# -*- coding: utf-8 -*-

"""Tests for :mod:`sincomp._internal.auxiliary`.

The tests verify that ``split_data`` splits an index array into two
deterministic parts for a fixed random state, and that ``intern``
shares the distinct strings of an array through a cache.
"""

__author__ = "黄艺华 <lernanto@foxmail.com>"


import unittest

import numpy

from sincomp._internal import auxiliary


class TestAuxiliary(unittest.TestCase):
    """Test the auxiliary helper functions."""

    def test_split_data(self):
        # the same random state produces the same split of the input
        ori = numpy.random.choice(20, size=100)
        a1, b1 = auxiliary.split_data(ori, random_state=123)
        a2, b2 = auxiliary.split_data(ori, random_state=123)
        self.assertTrue(numpy.all(a1 == a2) and numpy.all(b1 == b2))

    def test_intern(self):
        # equal strings share one object per distinct value held by
        # the cache, missing values pass through unchanged, and the
        # cache is shared across the interned arrays
        cache = {}
        first = auxiliary.intern(
            numpy.array(["x", "y", None, "x"], dtype=object), cache
        )
        second = auxiliary.intern(
            numpy.array(["y", None, "z", "y"], dtype=object), cache
        )
        self.assertIs(first[0], first[3])
        self.assertIs(first[1], second[0])
        self.assertIsNone(first[2])
        self.assertCountEqual(list(cache), ["x", "y", "z"])


if __name__ == "__main__":
    unittest.main()

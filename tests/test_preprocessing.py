# -*- coding: utf-8 -*-

"""Tests for the public preprocessing facade."""

__author__ = "黄艺华 <lernanto@foxmail.com>"

import unittest

from sincomp.preprocessing import long_to_wide

from common import make_long


class TestLongToWide(unittest.TestCase):
    """Test the public ``sincomp.preprocessing.long_to_wide`` function."""

    def test_transform_converts_long_form_to_wide(self):
        # the wide table holds one row per character and one column
        # group per dialect feature
        data = make_long()
        wide = long_to_wide(
            data,
            index="cid",
            columns="did",
            values=[
                "initial", "medial", "nucleus", "coda", "tone",
            ],
            aggfunc="first",
        )

        self.assertEqual(wide.shape[0], data["cid"].nunique())
        self.assertEqual(wide.columns.nlevels, 2)
        self.assertListEqual(
            sorted(set(wide.columns.get_level_values(1))),
            ["coda", "initial", "medial", "nucleus", "tone"],
        )


if __name__ == "__main__":
    unittest.main()

# -*- coding: utf-8 -*-

"""Tests for the public preprocessing facade."""

__author__ = "黄艺华 <lernanto@foxmail.com>"

import unittest

import pandas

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

    def test_join_aggfunc_joins_duplicates_with_a_space(self):
        # the two samples of 重 (0981) in 23C57 join their values with
        # a space, single samples keep their own values
        wide = long_to_wide(
            make_long(),
            index="cid",
            columns="did",
            values=["initial", "tone"],
            aggfunc="join",
        )

        self.assertEqual(wide.loc["0981", ("23C57", "initial")], "ɗ ɗ")
        self.assertEqual(wide.loc["0981", ("23C57", "tone")], "22 42")
        self.assertEqual(wide.loc["0024", ("08533", "initial")], "x")

    def test_join_aggfunc_missing_group_joins_to_missing_value(self):
        # a duplicate group holding no value joins to a missing value
        # rather than an empty string: the two samples of 重 (0981) in
        # 23C57 lose their tone values
        data = make_long()[["did", "cid", "initial", "tone"]]
        data.loc[data.index[-2:], "tone"] = None
        wide = long_to_wide(
            data, index="cid", columns="did", aggfunc="join"
        )

        self.assertTrue(pandas.isna(wide.loc["0981", ("23C57", "tone")]))
        self.assertEqual(wide.loc["0981", ("23C57", "initial")], "ɗ ɗ")

    def test_missing_group_is_kept_and_filled(self):
        # a character-dialect combination holding no value at all forms
        # an all-missing group, which is kept and filled instead of
        # being dropped
        data = make_long()[["did", "cid", "initial", "tone"]].copy()
        mask = (data["did"] == "08533") & (data["cid"] == "0024")
        data.loc[mask, ["initial", "tone"]] = None
        wide = long_to_wide(
            data,
            index="cid",
            columns="did",
            values=["initial", "tone"],
            fill_value="",
        )

        self.assertEqual(wide.loc["0024", ("08533", "initial")], "")
        self.assertEqual(wide.loc["0024", ("08533", "tone")], "")
        self.assertEqual(wide.loc["0024", ("23C57", "initial")], "ɦ")

    def test_missing_column_group_is_kept(self):
        # the whole tone column of a dialect holds no value: the
        # column group is kept with missing cells instead of being
        # dropped by the pivot
        data = make_long()[["did", "cid", "tone"]].copy()
        data.loc[data["did"] == "08533", "tone"] = None
        wide = long_to_wide(
            data, index="cid", columns="did", values="tone"
        )

        self.assertIn("08533", wide.columns)
        self.assertIn("23C57", wide.columns)
        self.assertTrue(pandas.isna(wide["08533"]).all())
        self.assertEqual(wide.loc["0024", "23C57"], "31")

    def test_sort_false_keeps_appearance_order(self):
        # the reversed records make the appearance order differ from
        # the sorted one: sort=False keeps the former while the
        # default sorts the rows and the column groups. The duplicate
        # dialect-character pairs are dropped first so that the
        # column groups keep the appearance order of the records.
        data = make_long()[["did", "cid", "tone"]]
        data = data.drop_duplicates(subset=["did", "cid"]).iloc[::-1]
        wide = long_to_wide(
            data, index="did", columns="cid", values=["tone"], sort=False
        )
        sorted_wide = long_to_wide(
            data, index="did", columns="cid", values=["tone"]
        )

        self.assertEqual(list(wide.index), ["23C57", "08533"])
        self.assertEqual(list(sorted_wide.index), ["08533", "23C57"])
        self.assertEqual(
            wide.columns.get_level_values(0).unique().tolist(),
            data["cid"].drop_duplicates().tolist(),
        )
        self.assertEqual(
            sorted_wide.columns.get_level_values(0).unique().tolist(),
            sorted(data["cid"].unique()),
        )

    def test_drops_samples_with_missing_keys(self):
        # a record without an index or column key cannot be aligned
        # and is dropped instead of forming a missing label
        data = make_long()[["did", "cid", "tone"]].copy()
        mask = (data["did"] == "08533") & (data["cid"] == "0054")
        data.loc[mask, "did"] = None
        wide = long_to_wide(
            data, index="cid", columns="did", values=["tone"]
        )

        self.assertFalse(pandas.isna(wide.index).any())
        self.assertFalse(
            pandas.isna(wide.columns.get_level_values(0)).any()
        )
        self.assertTrue(pandas.isna(wide.loc["0054", ("08533", "tone")]))


if __name__ == "__main__":
    unittest.main()

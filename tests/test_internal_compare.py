# -*- coding: utf-8 -*-

"""Tests for :mod:`sincomp._internal.compare`.

The tests verify the output type and shape of ``compliance`` on normal
data and its edge cases: a single dialect, a rule referencing a
character absent from the data, and a rule with an empty character set.
"""

__author__ = "黄艺华 <lernanto@foxmail.com>"


import unittest

import pandas

from common import make_rules, make_wide

from sincomp._internal import compare


class TestCompare(unittest.TestCase):
    """Test the rule compliance computation of the wide feature tables."""

    def test_compliance(self):
        # the compliance of every dialect with every rule is a value
        # inside [0, 1]
        compliances = compare.compliance(make_wide(), make_rules())

        self.assertIsInstance(compliances, pandas.DataFrame)
        self.assertTupleEqual(compliances.shape, (2, 7))
        self.assertGreaterEqual(compliances.min(axis=None), 0)
        self.assertLessEqual(compliances.max(axis=None), 1)

    def test_compliance_single_dialect(self):
        compliances = compare.compliance(
            make_wide().iloc[:, :7], make_rules()
        )

        self.assertIsInstance(compliances, pandas.DataFrame)
        self.assertTupleEqual(compliances.shape, (1, 7))

    def test_compliance_character_not_exist(self):
        # a rule character missing from the data does not raise; the
        # character 0023 is recorded by no mock dialect
        rule = make_rules().iloc[0]
        rules = pandas.DataFrame(
            [{
                "feature": rule["feature"],
                "cid1": [*rule["cid1"], "0023"],
                "cid2": rule["cid2"],
            }]
        )
        compare.compliance(make_wide(), rules)

    def test_compliance_empty_character(self):
        # a rule with an empty character set yields missing compliances
        rule = make_rules().iloc[0]
        rules = pandas.DataFrame(
            [{"feature": rule["feature"], "cid1": [], "cid2": rule["cid2"]}]
        )
        compliances = compare.compliance(make_wide(), rules)

        self.assertTrue(compliances.isna().all(axis=None))


if __name__ == "__main__":
    unittest.main()

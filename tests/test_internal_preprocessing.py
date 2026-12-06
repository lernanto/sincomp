# -*- coding: utf-8 -*-

"""Tests for :mod:`sincomp._internal.preprocessing`.

The tests verify the cleaning functions of the phone transcriptions,
and the romanization recognition and parsing.
"""

__author__ = "黄艺华 <lernanto@foxmail.com>"


import unittest

import numpy
import pandas

from sincomp._internal import preprocessing

from common import make_long


class TestPreprocessing(unittest.TestCase):
    """Test the preprocessing functions on the feature values."""

    def setUp(self):
        super().setUp()

        # the sample table comes straight from the in-memory mock data
        self.data = make_long()

    def test_clean_ipa(self):
        # cleaning keeps the shape of the input column
        clean = preprocessing.clean_ipa(self.data.loc[:, "initial"])
        self.assertEqual(clean.shape, self.data.loc[:, "initial"].shape)

    def test_clean_initial(self):
        clean = preprocessing.clean_initial(self.data.loc[:, "initial"])
        self.assertEqual(clean.shape, self.data.loc[:, "initial"].shape)

    def test_clean_final(self):
        clean = preprocessing.clean_final(self.data.loc[:, "final"])
        self.assertEqual(clean.shape, self.data.loc[:, "final"].shape)

    def test_clean_tone(self):
        clean = preprocessing.clean_tone(self.data.loc[:, "tone"])
        self.assertEqual(clean.shape, self.data.loc[:, "tone"].shape)

    def test_get_romanization_type(self):
        # the romanization of the sample data is recognized as one of
        # the supported schemes
        self.assertIn(
            preprocessing.get_romanization_type(
                "".join(
                    self.data.loc[:, ["initial", "final"]].fillna("")
                    .apply("".join, axis=1)
                )
            ),
            (
                "IPA",
                "pinyin",
                "jyutping",
                "beh-oe-ji",
                "romaji",
                "romaja",
                "quoc ngu",
                "other"
            )
        )

    def test_parse_str(self):
        # parsing a toneless phone splits it into initial and final
        # segments
        initial, final = preprocessing.parse("xu")
        self.assertEqual(initial, "x")
        self.assertEqual(final, "u")

    def test_parse_str_noise(self):
        # noisy syllables are still split, the pattern allowing the
        # segments to be non-contiguous
        segments = preprocessing.parse("x!u")
        self.assertListEqual(segments, ["x", "u"])

        segments = preprocessing.parse("!xu")
        self.assertListEqual(segments, ["x", "u"])

    def test_parse_str_tone(self):
        # strings containing tone value digits do not match, for tone
        # characters are never skipped by the pattern
        segments = preprocessing.parse("xu533")
        self.assertListEqual(segments, [None, None])

        segments = preprocessing.parse("53")
        self.assertListEqual(segments, [None, None])

    def test_parse_array(self):
        segments = preprocessing.parse(["xu", "pu"])
        self.assertIsInstance(segments, numpy.ndarray)
        self.assertListEqual(
            segments.tolist(),
            [
                ["x", "u"],
                ["p", "u"]
            ]
        )

    def test_parse_syllable_str(self):
        # parsing a syllable splits it into initial, medial, nucleus, coda
        # and tone segments
        segments = preprocessing.parse_syllable("xu533")
        self.assertListEqual(segments, ["x", "", "u", "", "533"])

        segments = preprocessing.parse_syllable("xuan53")
        self.assertListEqual(segments, ["x", "u", "a", "n", "53"])

        segments = preprocessing.parse_syllable("piu53")
        self.assertListEqual(segments, ["p", "", "i", "u", "53"])

    def test_parse_syllable_str_tone_only(self):
        # a string of tone value digits only is parsed as tone only, with
        # empty initial, medial, nucleus and coda segments
        segments = preprocessing.parse_syllable("53")
        self.assertListEqual(segments, ["", "", "", "", "53"])

        segments = preprocessing.parse_syllable("533")
        self.assertListEqual(segments, ["", "", "", "", "533"])

    def test_parse_syllable_str_noise(self):
        # noisy syllables are still split, the pattern allowing the
        # segments to be non-contiguous and the match not to cover the
        # whole string, e.g. non-IPA characters or merged syllables
        segments = preprocessing.parse_syllable("x!u53")
        self.assertListEqual(segments, ["x", "", "u", "", "53"])

        segments = preprocessing.parse_syllable("!xu53")
        self.assertListEqual(segments, ["x", "", "u", "", "53"])

        segments = preprocessing.parse_syllable("teq54")
        self.assertListEqual(segments, [None] * 5)

        segments = preprocessing.parse_syllable("xu533tʂɤ51")
        self.assertListEqual(segments, ["x", "", "u", "", "533"])

    def test_parse_syllable_array(self):
        segments = preprocessing.parse_syllable(["xu533", "xuan53"])
        self.assertIsInstance(segments, numpy.ndarray)
        self.assertListEqual(
            segments.tolist(),
            [
                ["x", "", "u", "", "533"],
                ["x", "u", "a", "n", "53"]
            ]
        )

    def test_parse_syllable_series(self):
        segments = preprocessing.parse_syllable(
            pandas.Series(["xu533", "xuan53"])
        )
        self.assertIsInstance(segments, pandas.DataFrame)
        self.assertListEqual(
            segments.columns.tolist(),
            ["initial", "medial", "nucleus", "coda", "tone"]
        )
        self.assertListEqual(
            segments.to_numpy().tolist(),
            [
                ["x", "", "u", "", "533"],
                ["x", "u", "a", "n", "53"]
            ]
        )

    def test_parse_syllable_without_tone_str(self):
        # parsing a toneless syllable splits it into initial, medial,
        # nucleus and coda segments
        segments = preprocessing.parse_syllable_without_tone("pɔk")
        self.assertListEqual(segments, ["p", "", "ɔ", "k"])

        segments = preprocessing.parse_syllable_without_tone("xuan")
        self.assertListEqual(segments, ["x", "u", "a", "n"])

        segments = preprocessing.parse_syllable_without_tone("piu")
        self.assertListEqual(segments, ["p", "", "i", "u"])

        segments = preprocessing.parse_syllable_without_tone("x!u")
        self.assertListEqual(segments, ["x", "", "u", ""])

        # two merged finals are split as much as possible
        segments = preprocessing.parse_syllable_without_tone("utyt")
        self.assertListEqual(segments, ["", "", "u", "t"])

        # a string of tone value digits only is not a toneless syllable
        segments = preprocessing.parse_syllable_without_tone("53")
        self.assertListEqual(segments, [None] * 4)

    def test_parse_syllable_without_tone_series(self):
        # readings of the MCPDict dataset end with tone category digits
        # instead of tone values; the string before the tone category
        # should be extracted before parsing
        originals = pandas.Series(["pɔk8", "kʰip7", "ɡəʔ8"]).str.extract(
            r"([^0-9]*)"
        ).iloc[:, 0]
        segments = preprocessing.parse_syllable_without_tone(originals)
        self.assertIsInstance(segments, pandas.DataFrame)
        self.assertListEqual(
            segments.columns.tolist(),
            ["initial", "medial", "nucleus", "coda"]
        )
        self.assertListEqual(
            segments.to_numpy().tolist(),
            [
                ["p", "", "ɔ", "k"],
                ["kʰ", "", "i", "p"],
                ["ɡ", "", "ə", "ʔ"]
            ]
        )

    def test_parse_final_str(self):
        # parsing a final splits it into medial, nucleus and coda segments
        segments = preprocessing.parse_final("uan")
        self.assertListEqual(segments, ["u", "a", "n"])

        segments = preprocessing.parse_final("u")
        self.assertListEqual(segments, ["", "u", ""])

        # the medials i and u yield in the two-vowel finals iu and ui,
        # where the first vowel is the nucleus and the second one the
        # vowel coda
        segments = preprocessing.parse_final("iu")
        self.assertListEqual(segments, ["", "i", "u"])

        segments = preprocessing.parse_final("ui")
        self.assertListEqual(segments, ["", "u", "i"])

    def test_parse_final_str_iu_ui(self):
        # the two-vowel finals iu and ui are split into the first vowel
        # as the nucleus and the second one as the vowel coda, the
        # medials i and u yield
        segments = preprocessing.parse_final("iu")
        self.assertListEqual(segments, ["", "i", "u"])

        segments = preprocessing.parse_final("ui")
        self.assertListEqual(segments, ["", "u", "i"])

    def test_parse_final_str_j_medial(self):
        # the semivowel j recorded within the final by CCR and other
        # datasets forms the two-phone medial jy/ji when a vowel follows
        segments = preprocessing.parse_final("jyu")
        self.assertListEqual(segments, ["jy", "u", ""])

        segments = preprocessing.parse_final("jyut")
        self.assertListEqual(segments, ["jy", "u", "t"])

        segments = preprocessing.parse_final("jia")
        self.assertListEqual(segments, ["ji", "a", ""])

    def test_parse_final_str_double_medial(self):
        # the double medial iu splits the final when no single-phone
        # medial can, e.g. when the i is followed by a vowel besides
        # the u
        segments = preprocessing.parse_final("iua")
        self.assertListEqual(segments, ["iu", "a", ""])

    def test_parse_final_str_medial_vowel_distance(self):
        # the medial is neither swallowed by a consonant nor satisfied
        # by a distant vowel: in the merged finals ut + a, the u cannot
        # be the medial of the a across the consonant t, so it is the
        # nucleus, the t the coda and the adjacent final ignored
        segments = preprocessing.parse_final("uta")
        self.assertListEqual(segments, ["", "u", "t"])

    def test_parse_final_str_consonant_nucleus(self):
        # a final may consist of a syllabic consonant only, which is
        # parsed as the nucleus
        segments = preprocessing.parse_final("ŋ")
        self.assertListEqual(segments, ["", "ŋ", ""])

    def test_parse_final_str_compound_coda(self):
        # a compound coda is the rare combination of a consonant and a
        # stop, including the glottal stop
        segments = preprocessing.parse_final("unt")
        self.assertListEqual(segments, ["", "u", "nt"])

    def test_parse_final_str_failure(self):
        # parsing fails when the string contains no final segment, e.g. a
        # tone value only string
        segments = preprocessing.parse_final("53")
        self.assertListEqual(segments, [None, None, None])

        segments = preprocessing.parse_final("533")
        self.assertListEqual(segments, [None, None, None])

    def test_parse_final_str_noise(self):
        # noisy finals are still split, the pattern allowing the segments
        # to be non-contiguous and the match not to cover the whole string
        segments = preprocessing.parse_final("!uan")
        self.assertListEqual(segments, ["u", "a", "n"])

        segments = preprocessing.parse_final("u!a")
        self.assertListEqual(segments, ["u", "a", ""])

        # utyt consists of two merged finals ut and yt; the segments of
        # one of them are extracted as much as possible
        segments = preprocessing.parse_final("utyt")
        self.assertListEqual(segments, ["", "u", "t"])

    def test_parse_final_series(self):
        segments = preprocessing.parse_final(pandas.Series(["uan", "u"]))
        self.assertIsInstance(segments, pandas.DataFrame)
        self.assertListEqual(
            segments.columns.tolist(), ["medial", "nucleus", "coda"]
        )
        self.assertListEqual(
            segments.to_numpy().tolist(),
            [
                ["u", "a", "n"],
                ["", "u", ""]
            ]
        )


if __name__ == "__main__":
    unittest.main()

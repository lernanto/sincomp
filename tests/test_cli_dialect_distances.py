# -*- coding: utf-8 -*-

"""Tests for the dialect conditional entropy CLI
(:mod:`sincomp.cli.dialect_distances`).

The tests verify the computation of pairwise dialect conditional entropies
from a local dataset directory: the output file naming, the selection
of the pronunciation features, and the creation of the output parent
directories.
"""

__author__ = "黄艺华 <lernanto@foxmail.com>"

import os
import unittest
from unittest import mock

import numpy
import pandas

from sincomp.cli import dialect_distances as dialect_distances_cli

from common import mock_cache_dir, mock_dataset_dir, patch, unpatch


class TestDialectDistancesCli(unittest.TestCase):
    """Test the dialect conditional entropy command."""

    def setUp(self):
        super().setUp()

        # the mock dataset directory lives in the virtual file system
        # mounted by patch
        self.patchers = patch()
        self.addCleanup(unpatch, self.patchers)

    def test_creates_output_parent_directories(self):
        # the output parent directories are created when missing
        output = os.path.join(
            mock_cache_dir, "similarity", "nested", "output.csv"
        )
        self.assertEqual(
            dialect_distances_cli.main([
                "-o", output,
                os.path.join(mock_dataset_dir, "custom_dataset1"),
            ]),
            0,
        )
        self.assertTrue(os.path.isfile(output))

    def test_writes_output_file(self):
        # the distance matrix is written to the given output file
        output = os.path.join(
            mock_cache_dir, "similarity", "methods", "entropy.csv"
        )
        self.assertEqual(
            dialect_distances_cli.main([
                "-o", output, os.path.join(mock_dataset_dir, "custom_dataset1"),
            ]),
            0,
        )
        result = pandas.read_csv(output, index_col=0)
        # the entropy matrix is square over the dialects
        self.assertEqual(result.shape[0], result.shape[1])
        self.assertGreater(len(result), 0)

    def test_symmetric_entropy_matrix(self):
        # every destination column is normalized by the mocked
        # directional self-entropy, negative excess uncertainties are
        # clipped to zero, the diagonal is zero, and the result is
        # averaged with its transpose
        output = os.path.join(mock_cache_dir, "similarity", "symmetric.csv")
        directional = pandas.DataFrame(
            [[1.0, 2.0], [4.0, 3.0]],
            index=["d1", "d2"],
            columns=["d1", "d2"],
        )
        with mock.patch.object(
            dialect_distances_cli,
            "conditional_entropy",
            return_value=directional,
        ):
            self.assertEqual(
                dialect_distances_cli.main([
                    "--min-coverage", "-0.5",
                    "-o", output,
                    os.path.join(mock_dataset_dir, "custom_dataset1"),
                ]),
                0,
            )

        result = pandas.read_csv(output, index_col=0).to_numpy()
        numpy.testing.assert_array_equal(
            result,
            numpy.array([[0.0, 1.5], [1.5, 0.0]]),
        )

    def test_unknown_self_entropy_leaves_column_unnormalized(self):
        # a destination dialect whose self-entropy is unknown is not
        # normalized, and its diagonal is still zero
        output = os.path.join(mock_cache_dir, "similarity", "unknown.csv")
        directional = pandas.DataFrame(
            [[numpy.nan, 2.0], [4.0, 3.0]],
            index=["d1", "d2"],
            columns=["d1", "d2"],
        )
        with mock.patch.object(
            dialect_distances_cli,
            "conditional_entropy",
            return_value=directional,
        ):
            self.assertEqual(
                dialect_distances_cli.main([
                    "-o", output,
                    os.path.join(mock_dataset_dir, "custom_dataset1"),
                ]),
                0,
            )

        result = pandas.read_csv(output, index_col=0).to_numpy()
        numpy.testing.assert_array_equal(
            result,
            numpy.array([[0.0, 2.0], [2.0, 0.0]]),
        )

    def test_features_option_selects_columns(self):
        # a subset of the pronunciation features can be selected for
        # the distance computation
        output = os.path.join(mock_cache_dir, "similarity", "features.csv")
        self.assertEqual(
            dialect_distances_cli.main([
                "--features", "initial", "tone",
                "-o", output,
                os.path.join(mock_dataset_dir, "custom_dataset1"),
            ]),
            0,
        )
        self.assertTrue(os.path.isfile(output))
        result = pandas.read_csv(output, index_col=0)
        self.assertEqual(result.shape[0], result.shape[1])
        self.assertGreater(len(result), 0)

    def test_feature_pairs_combine_the_selected_columns(self):
        # the crossed feature of a sample joins the two selected
        # values with an underscore, and the readings of one character
        # are joined with spaces in the wide cell
        captured = {}
        output = os.path.join(mock_cache_dir, "similarity", "pairs.csv")
        with mock.patch.object(
            dialect_distances_cli,
            "conditional_entropy",
            side_effect=self._capture_entropy(captured),
        ):
            self.assertEqual(
                dialect_distances_cli.main([
                    "--features", "initial", "tone",
                    "-o", output,
                    os.path.join(mock_dataset_dir, "custom_dataset1"),
                ]),
                0,
            )

        source = captured["source"]
        self.assertEqual(source.loc["0024", ("08533", "initial_tone")], "x_533")
        self.assertEqual(
            source.loc["0028", ("23C57", "initial_tone")], "ɓ_31 ɓ_31"
        )
        # the character 0107 is not recorded by the dialect 08533
        self.assertEqual(source.loc["0107", ("08533", "initial_tone")], "")

    def test_coverage_filters_characters_by_distinct_dialects(self):
        # the character 0107 is recorded by one dialect only, so it
        # does not meet a coverage of 0.75
        output = os.path.join(mock_cache_dir, "similarity", "coverage.csv")
        for threshold, expected in (("0.1", True), ("0.75", False)):
            with self.subTest(threshold=threshold):
                captured = {}
                with mock.patch.object(
                    dialect_distances_cli,
                    "conditional_entropy",
                    side_effect=self._capture_entropy(captured),
                ):
                    self.assertEqual(
                        dialect_distances_cli.main([
                            "--min-coverage", threshold,
                            "-o", output,
                            os.path.join(mock_dataset_dir, "custom_dataset1"),
                        ]),
                        0,
                    )
                characters = captured["source"].index.tolist()
                self.assertEqual("0107" in characters, expected)

    def test_nonpositive_minimum_coverage_disables_filtering(self):
        # a coverage of zero or less keeps every character, including
        # the ones recorded by a single dialect
        output = os.path.join(mock_cache_dir, "similarity", "nocoverage.csv")
        characters = []
        for threshold in ("0", "-0.5"):
            with self.subTest(threshold=threshold):
                captured = {}
                with mock.patch.object(
                    dialect_distances_cli,
                    "conditional_entropy",
                    side_effect=self._capture_entropy(captured),
                ):
                    self.assertEqual(
                        dialect_distances_cli.main([
                            "--min-coverage", threshold,
                            "-o", output,
                            os.path.join(mock_dataset_dir, "custom_dataset1"),
                        ]),
                        0,
                    )
                characters.append(captured["source"].index.tolist())
        self.assertIn("0107", characters[0])
        self.assertListEqual(characters[0], characters[1])

    def test_minimum_coverage_option(self):
        args = dialect_distances_cli.build_parser().parse_args(
            ["--min-coverage", "0.4"]
        )
        self.assertEqual(args.min_coverage, 0.4)

    def test_jobs_option_is_forwarded(self):
        # the number of parallel jobs defaults to zero, and values of
        # zero or below run sequentially, while positive values are
        # passed through to the conditional entropy computation
        args = dialect_distances_cli.build_parser().parse_args([])
        self.assertEqual(args.jobs, 0)
        args = dialect_distances_cli.build_parser().parse_args(
            ["--jobs", "2"]
        )
        self.assertEqual(args.jobs, 2)

        output = os.path.join(mock_cache_dir, "similarity", "jobs.csv")
        forwarded = {}

        def stub(source, target, **kwargs):
            forwarded["n_jobs"] = kwargs.get("n_jobs")
            dialects = source.columns.get_level_values(0).unique()
            return pandas.DataFrame(
                numpy.zeros((len(dialects), len(dialects))),
                index=dialects,
                columns=dialects,
            )

        for threshold, expected in (
            (None, None), ("-1", None), ("2", 2),
        ):
            argv = [] if threshold is None else ["--jobs", threshold]
            with self.subTest(jobs=threshold):
                with mock.patch.object(
                    dialect_distances_cli,
                    "conditional_entropy",
                    side_effect=stub,
                ):
                    self.assertEqual(
                        dialect_distances_cli.main([
                            *argv,
                            "-o", output,
                            os.path.join(
                                mock_dataset_dir, "custom_dataset1"
                            ),
                        ]),
                        0,
                    )
                self.assertEqual(forwarded["n_jobs"], expected)

    def test_nonfinite_minimum_coverage_is_rejected(self):
        # a coverage that is not a finite number is rejected
        for value in ("nan", "inf", "-inf"):
            with self.subTest(value=value):
                with self.assertRaises(SystemExit):
                    dialect_distances_cli.main([
                        "--min-coverage", value,
                        os.path.join(mock_dataset_dir, "custom_dataset1"),
                    ])

    def test_minimum_coverage_above_one_counts_dialects(self):
        # a coverage above one is the required number of dialects:
        # two dialects keep every character except 0107, which is
        # recorded by one dialect only, and three dialects keep none
        output = os.path.join(mock_cache_dir, "similarity", "count.csv")
        with self.subTest(threshold="2"):
            captured = {}
            with mock.patch.object(
                dialect_distances_cli,
                "conditional_entropy",
                side_effect=self._capture_entropy(captured),
            ):
                self.assertEqual(
                    dialect_distances_cli.main([
                        "--min-coverage", "2",
                        "-o", output,
                        os.path.join(mock_dataset_dir, "custom_dataset1"),
                    ]),
                    0,
                )
            self.assertListEqual(
                captured["source"].index.tolist(),
                [
                    "0024", "0028", "0046", "0054", "0059", "0108", "0163",
                    "0212", "0346", "0454", "0517", "0520", "0538", "0563",
                    "0765", "0819", "0860", "0913", "0947", "0981",
                ],
            )
        with self.subTest(threshold="3"):
            with self.assertRaises(ValueError):
                dialect_distances_cli.main([
                    "--min-coverage", "3",
                    os.path.join(mock_dataset_dir, "custom_dataset1"),
                ])

    def test_minimum_coverage_of_one_keeps_complete_characters(self):
        # a coverage of one keeps only the characters recorded by every
        # dialect of the dataset: every mock character except 0107,
        # which is recorded by one dialect only
        output = os.path.join(mock_cache_dir, "similarity", "complete.csv")
        captured = {}
        with mock.patch.object(
            dialect_distances_cli,
            "conditional_entropy",
            side_effect=self._capture_entropy(captured),
        ):
            self.assertEqual(
                dialect_distances_cli.main([
                    "--min-coverage", "1",
                    "-o", output,
                    os.path.join(mock_dataset_dir, "custom_dataset1"),
                ]),
                0,
            )

        self.assertListEqual(
            captured["source"].index.tolist(),
            [
                "0024", "0028", "0046", "0054", "0059", "0108", "0163",
                "0212", "0346", "0454", "0517", "0520", "0538", "0563",
                "0765", "0819", "0860", "0913", "0947", "0981",
            ],
        )

    def _capture_entropy(self, captured):
        """Return a stub recording the wide tables it receives.

        The stub returns a zero matrix over the dialects of the source
        table, so that the command can normalize and average it with
        its transpose.
        """

        def stub(source, target, **kwargs):
            captured["source"] = source
            captured["target"] = target
            dialects = source.columns.get_level_values(0).unique()
            return pandas.DataFrame(
                numpy.zeros((len(dialects), len(dialects))),
                index=dialects,
                columns=dialects,
            )

        return stub

    def test_pair_features_are_built_from_the_selected_columns(self):
        # the source table holds one crossed feature per pair of the
        # selected raw columns, the target table the raw columns
        captured = {}
        output = os.path.join(mock_cache_dir, "similarity", "pairs.csv")
        with mock.patch.object(
            dialect_distances_cli,
            "conditional_entropy",
            side_effect=self._capture_entropy(captured),
        ):
            self.assertEqual(
                dialect_distances_cli.main([
                    "--features", "initial", "tone",
                    "-o", output,
                    os.path.join(mock_dataset_dir, "custom_dataset1"),
                ]),
                0,
            )

        source = captured["source"]
        target = captured["target"]
        dialects = source.columns.get_level_values(0).unique().tolist()
        self.assertListEqual(
            source.columns.get_level_values(1).unique().tolist(),
            ["initial_tone"],
        )
        self.assertListEqual(
            target.columns.get_level_values(1).unique().tolist(),
            ["initial", "tone"],
        )
        self.assertEqual(len(dialects), 2)
        self.assertEqual(source.shape[1], len(dialects))
        self.assertEqual(target.shape[1], len(dialects) * 2)
        self.assertListEqual(source.index.tolist(), target.index.tolist())

    def test_interns_pair_feature_strings(self):
        # equal pair values share one string object in the source
        # table, holding one object per distinct value instead of one
        # per cell
        captured = {}
        output = os.path.join(mock_cache_dir, "similarity", "interned.csv")
        with mock.patch.object(
            dialect_distances_cli,
            "conditional_entropy",
            side_effect=self._capture_entropy(captured),
        ):
            self.assertEqual(
                dialect_distances_cli.main([
                    "--features", "initial", "tone",
                    "-o", output,
                    os.path.join(mock_dataset_dir, "custom_dataset1"),
                ]),
                0,
            )

        source = captured["source"]
        seen = {}
        cells = 0
        for column in source.columns:
            for value in source[column].dropna():
                # the empty string is a CPython singleton shared by the
                # matrix initialization of build_wide, exclude it from
                # the sharing check
                if value == "":
                    continue
                cells += 1
                if value in seen:
                    self.assertIs(value, seen[value])
                else:
                    seen[value] = value
        # the fixture holds repeated pair values to share
        self.assertLess(len(seen), cells)

    def test_default_features_build_all_pairs(self):
        # the five default raw columns yield ten crossed features
        captured = {}
        output = os.path.join(mock_cache_dir, "similarity", "allpairs.csv")
        with mock.patch.object(
            dialect_distances_cli,
            "conditional_entropy",
            side_effect=self._capture_entropy(captured),
        ):
            self.assertEqual(
                dialect_distances_cli.main([
                    "-o", output,
                    os.path.join(mock_dataset_dir, "custom_dataset1"),
                ]),
                0,
            )

        source = captured["source"]
        pairs = source.columns.get_level_values(1).unique()
        self.assertEqual(len(pairs), 10)
        features = captured["target"].columns.get_level_values(1).unique()
        self.assertEqual(len(features), 5)

    def test_minimum_coverage_filters_characters(self):
        # a higher minimum coverage retains fewer characters
        output = os.path.join(mock_cache_dir, "similarity", "coverage.csv")
        counts = {}
        for threshold in ("0", "0.9"):
            captured = {}
            with mock.patch.object(
                dialect_distances_cli,
                "conditional_entropy",
                side_effect=self._capture_entropy(captured),
            ):
                self.assertEqual(
                    dialect_distances_cli.main([
                        "--min-coverage", threshold,
                        "-o", output,
                        os.path.join(mock_dataset_dir, "custom_dataset1"),
                    ]),
                    0,
                )
            counts[threshold] = len(captured["source"].index)

        self.assertGreater(counts["0"], 0)
        self.assertLessEqual(counts["0.9"], counts["0"])

    def test_output_matrix_is_symmetric(self):
        # the written matrix averages the directional result with its
        # transpose
        output = os.path.join(mock_cache_dir, "similarity", "average.csv")
        self.assertEqual(
            dialect_distances_cli.main([
                "-o", output,
                os.path.join(mock_dataset_dir, "custom_dataset1"),
            ]),
            0,
        )
        result = pandas.read_csv(output, index_col=0)
        values = result.to_numpy()
        numpy.testing.assert_allclose(
            values,
            values.T,
        )
        # the diagonal is zero by definition and no dialect predicts
        # another one better than itself
        numpy.testing.assert_array_equal(
            numpy.diag(values),
            numpy.zeros(len(values)),
        )
        self.assertGreaterEqual(numpy.nanmin(values), 0.0)


if __name__ == "__main__":
    unittest.main()

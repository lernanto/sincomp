# -*- coding: utf-8 -*-

"""Tests for the public dataset facade :mod:`sincomp.datasets`.

The tests verify the registry of the predefined datasets, loading a
custom dataset from a directory or a single CSV file through ``get``,
the random dataset generation facade ``make_dataset``, and the cache
directories of the standard datasets derived from the
``SINCOMP_CACHE`` environment variable. No test requires network
access.
"""

__author__ = "黄艺华 <lernanto@foxmail.com>"

import os
import unittest

import sincomp.datasets

from common import mock_dataset_dir, patch, unpatch


class TestPredefined(unittest.TestCase):
    """Test the registry and the lookup of the predefined datasets."""

    def setUp(self):
        super().setUp()

        self.patchers = patch()
        self.addCleanup(unpatch, self.patchers)

    def test_predefined_lists_all_registered_names(self):
        # predefined only returns the names of the standard datasets
        # without loading them, every name is accepted by get
        self.assertEqual(
            sincomp.datasets.predefined(),
            ["beidazihui", "CCR", "MCPDict", "zhongguoyuyan"],
        )

    def test_get_returns_predefined_datasets_by_name(self):
        # the lookup is case-insensitive for the names that differ in
        # case, and the standard datasets are singletons
        self.assertIs(sincomp.datasets.get("CCR"), sincomp.datasets.get("ccr"))
        self.assertIs(
            sincomp.datasets.get("MCPDict"), sincomp.datasets.get("mcpdict")
        )

    def test_get_unknown_name_returns_none(self):
        # a name that is neither registered nor an existing path warns
        # and returns None
        self.assertIsNone(sincomp.datasets.get("no_such_dataset"))


class TestGetCustom(unittest.TestCase):
    """Test loading custom datasets from local files and directories."""

    def setUp(self):
        super().setUp()

        self.patchers = patch()
        self.addCleanup(unpatch, self.patchers)

    def test_get_directory(self):
        # a directory of per-dialect CSV files loads as a file dataset
        # whose samples hold the standard feature columns
        dataset = sincomp.datasets.get(
            os.path.join(mock_dataset_dir, "custom_dataset1")
        )
        self.assertIsNotNone(dataset)
        # the recorded final column is kept and the pronunciation
        # column is joined from the feature value columns
        self.assertListEqual(
            sorted(dataset.data.columns),
            [
                "character",
                "cid",
                "coda",
                "did",
                "final",
                "initial",
                "medial",
                "nucleus",
                "pronunciation",
                "tone",
            ],
        )

    def test_get_csv_file(self):
        # a single CSV file loads as a dataset named after the file;
        # one of the mock dataset files is reused instead of writing
        # a dedicated fixture file
        path = os.path.join(mock_dataset_dir, "custom_dataset1", "08533.csv")
        dataset = sincomp.datasets.get(path)
        self.assertEqual(dataset.name, "08533")
        self.assertEqual(len(dataset.data), 20)

    def test_get_missing_path_returns_none(self):
        # the missing path is checked inside the virtual file system
        self.assertIsNone(
            sincomp.datasets.get(os.path.join(mock_dataset_dir, "no_such_dir"))
        )


class TestMakeDataset(unittest.TestCase):
    """Test the random dataset generation facade."""

    def setUp(self):
        super().setUp()

        self.patchers = patch()
        self.addCleanup(unpatch, self.patchers)

    def test_make_dataset_returns_long_form_records(self):
        # the simulated dataset holds the standard long-form columns
        dataset = sincomp.datasets.make_dataset(
            n_initial=3, n_medial=2, n_nucleus=4, n_coda=2, n_tone=2,
            n_characters=10,
            max_dialects=4, n_iter=2, seed=42,
        )
        self.assertListEqual(
            sorted(dataset.data.columns),
            [
                "character",
                "cid",
                "coda",
                "did",
                "final",
                "initial",
                "medial",
                "nucleus",
                "pronunciation",
                "tone",
            ],
        )
        self.assertGreater(len(dataset.data), 0)

    def test_make_dataset_requires_feature_inventories(self):
        # without any feature inventory or character list the counts
        # cannot be inferred and the call is rejected
        with self.assertRaises(ValueError):
            sincomp.datasets.make_dataset(seed=42)


class TestCacheDirectories(unittest.TestCase):
    """Test the cache directories of the standard datasets."""

    def setUp(self):
        super().setUp()

        self.patchers = patch()
        self.addCleanup(unpatch, self.patchers)

    def test_standard_datasets_live_in_the_cache(self):
        # the cache directories are evaluated from the environment when
        # get creates the standard datasets on its first call, so every
        # standard dataset is rooted under the patched cache directory
        cache = os.environ["SINCOMP_CACHE"]
        for name, subdir in (
            ("beidazihui", "beidazihui"),
            ("CCR", "ccr"),
            ("MCPDict", "mcpdict"),
            ("zhongguoyuyan", "zhongguoyuyan"),
        ):
            dataset = sincomp.datasets.get(name)
            self.assertEqual(
                dataset._cache_dir,
                os.path.join(cache, "datasets", subdir),
            )


if __name__ == "__main__":
    unittest.main()

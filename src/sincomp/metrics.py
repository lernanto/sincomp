# -*- coding: utf-8 -*-

"""Directional similarity and conditional-entropy metrics.

This module provides :func:`chi2_similarity` and
:func:`conditional_entropy`, wrapping the pairwise dialect measures
implemented in the private ``sincomp._internal.similarity`` module.
Both functions return the directional result as it is computed; they
do not symmetrize it.
"""

__author__ = "黄艺华 <lernanto@foxmail.com>"


import numpy
import pandas

from ._internal.similarity import (
    chi2,
    conditional_entropy as _conditional_entropy,
)


def chi2_similarity(
    src: numpy.ndarray | pandas.DataFrame,
    dest: numpy.ndarray | pandas.DataFrame | None = None,
    n_features: int = 5,
    n_targets: int | None = None,
    n_jobs: int | None = None,
) -> numpy.ndarray | pandas.DataFrame:
    r"""Compute chi-square similarities between dialects.

    The score measures the association between the feature categories
    of two dialects. Every source feature is compared with every target
    feature by the Pearson chi-square statistic, standardized by its
    degrees of freedom; for each target feature the largest standardized
    score over the source features is retained, and these maxima are
    averaged over the target features. Larger values indicate stronger
    association and greater predictive similarity. This is a similarity
    score, not a probability or a distance.

    The score is directional in general: the maximum is taken over the
    source features for each target feature, so comparing two dialects
    in one direction is not the transpose of comparing them in the
    other direction. The function returns the directional result as-is.

    Feature combinations are not constructed here. Supply the feature
    columns to compare; the source and the target feature counts are
    independent, so the two tables need not hold the same number of
    feature columns per dialect. A cell can contain multiple
    whitespace-separated tokens. Each distinct token is encoded as
    present, and the tokens of a non-empty cell share unit total weight.
    Use an empty string for a missing value; NaN is rejected. Rows in
    `src` and `dest` must refer to the same aligned characters.

    Parameters
    ----------
    src : numpy.ndarray or pandas.DataFrame
        Source dialect table with one row per aligned character. A 2-D
        array stores ``n_features`` columns per dialect in dialect-major
        order. A DataFrame uses a two-level column index with dialect
        IDs in level 0 and feature names in level 1, grouped by dialect.
    dest : numpy.ndarray, pandas.DataFrame, or None, default=None
        Destination dialect table in the same layout as `src`. If
        ``None``, compare `src` with itself.
    n_features : int, default=5
        Number of source feature columns per dialect for array inputs.
        DataFrame inputs infer this from the dialect column groups.
    n_targets : int or None, default=None
        Number of target feature columns per dialect for array inputs.
        It is required when `dest` is an array. A DataFrame destination
        infers the count from its dialect column groups, which take
        precedence over the given value, and a ``None`` destination
        compares the source with itself.
    n_jobs : int or None, default=None
        Number of parallel jobs. ``None`` runs sequentially.

    Returns
    -------
    numpy.ndarray or pandas.DataFrame
        Similarity matrix of shape
        ``(n_src_dialects, n_dest_dialects)``. DataFrame inputs produce a
        DataFrame labeled by the source and destination dialect IDs.

    Notes
    -----
    For a source feature with :math:`r` categories and a target feature
    with :math:`c` categories, the statistic is standardized as
    :math:`(\chi^2 - k) / \sqrt{2k}`, where
    :math:`k = (r - 1)(c - 1)`. See the
    :mod:`sincomp._internal.similarity` module documentation for the
    full formula and the feature-token encoding details.

    Examples
    --------
    Compare two dialects, each with five feature columns:

    >>> import numpy as np
    >>> from sincomp.metrics import chi2_similarity
    >>> features = np.array([
    ...     ["x", "∅", "u", "∅", "533", "ɦ", "u", "ɛ", "∅", "31"],
    ...     ["p", "∅", "u", "∅", "533", "ɓ", "∅", "ɛ", "∅", "31"],
    ...     ["ph", "u", "ə", "∅", "45", "ph", "∅", "u", "∅", "44"],
    ... ], dtype=object)
    >>> scores = chi2_similarity(features, n_features=5)
    >>> scores.shape
    (2, 2)
    """

    return chi2(
        src,
        dest,
        n_features=n_features,
        n_targets=n_targets,
        n_jobs=1 if n_jobs is None else n_jobs,
    )


def conditional_entropy(
    src: numpy.ndarray | pandas.DataFrame,
    dest: numpy.ndarray | pandas.DataFrame | None = None,
    n_features: int = 5,
    n_targets: int | None = None,
    n_jobs: int | None = None,
) -> numpy.ndarray | pandas.DataFrame:
    r"""Compute directional conditional entropies between dialects.

    Conditional entropy measures the uncertainty remaining about destination
    feature categories after observing source feature categories:
    :math:`H(Y \mid X) = \sum_{x,y} P(x,y)\,[-\log P(y \mid x)]`.
    Every source feature predicts every target feature; for each target
    feature the lowest conditional entropy over the source features is
    retained, and these minima are summed over the target features.
    Lower values indicate less remaining uncertainty and greater
    predictive similarity.

    The measure is directional:
    :math:`H(Y \mid X)` generally differs from :math:`H(X \mid Y)`.
    This public function returns the underlying result without
    symmetrizing. If a symmetric distance is required, the caller can
    normalize every destination column against the self-entropy on the
    diagonal, and average the returned matrix with its transpose, as
    demonstrated in the example below.

    Feature combinations are not constructed here. Supply the feature
    columns to compare; the source and the target feature counts are
    independent, so the two tables need not hold the same number of
    feature columns per dialect. A cell can contain multiple
    whitespace-separated tokens. Each distinct token is encoded as
    present, and the tokens of a non-empty cell share unit total weight.
    Use an empty string for a missing value; NaN is rejected. Rows in
    `src` and `dest` must refer to the same aligned characters.

    Parameters
    ----------
    src : numpy.ndarray or pandas.DataFrame
        Source dialect table with one row per aligned character. A 2-D
        array stores ``n_features`` columns per dialect in dialect-major
        order. A DataFrame uses a two-level column index with dialect
        IDs in level 0 and feature names in level 1, grouped by dialect.
    dest : numpy.ndarray, pandas.DataFrame, or None, default=None
        Destination dialect table in the same layout as `src`. If
        ``None``, compare `src` with itself.
    n_features : int, default=5
        Number of source feature columns per dialect for array inputs.
        DataFrame inputs infer this from the dialect column groups.
    n_targets : int or None, default=None
        Number of target feature columns per dialect for array inputs.
        It is required when `dest` is an array. A DataFrame destination
        infers the count from its dialect column groups, which take
        precedence over the given value, and a ``None`` destination
        compares the source with itself.
    n_jobs : int or None, default=None
        Number of parallel jobs. ``None`` runs sequentially.

    Returns
    -------
    numpy.ndarray or pandas.DataFrame
        Directional conditional-entropy matrix of shape
        ``(n_src_dialects, n_dest_dialects)``. DataFrame inputs produce a
        DataFrame labeled by the source and destination dialect IDs.

    Notes
    -----
    Composite features can help reduce the sparsity of syllable-level
    observations. For dialects :math:`a` and :math:`b`, the result is
    :math:`H(Y_b \mid X_a) = \sum_j \min_i H(Y_{b,j} \mid X_{a,i})`.
    The full derivation and encoding details are in the
    :mod:`sincomp._internal.similarity` module documentation.

    Examples
    --------
    Predict the raw features of the destination dialects from the
    crossed features of the source dialects, normalize every
    destination column against the destination dialect's self-entropy,
    and average the two directions into a distance between the
    dialects, where smaller values mean more similar dialects:

    >>> import itertools
    >>> import numpy as np
    >>> import pandas as pd
    >>> from sincomp.metrics import conditional_entropy
    >>> from sincomp.preprocessing import long_to_wide
    >>> # the long-form records of two dialects, one row per character;
    >>> # the feature values are the same as in the example above
    >>> long = pd.DataFrame([
    ...     ("08533", "0024", "x", "∅", "u", "∅", "533"),
    ...     ("08533", "0028", "p", "∅", "u", "∅", "533"),
    ...     ("08533", "0059", "ph", "u", "ə", "∅", "45"),
    ...     ("23C57", "0024", "ɦ", "u", "ɛ", "∅", "31"),
    ...     ("23C57", "0028", "ɓ", "∅", "ɛ", "∅", "31"),
    ...     ("23C57", "0059", "ph", "∅", "u", "∅", "44"),
    ... ], columns=[
    ...     "did", "cid", "initial", "medial", "nucleus", "coda", "tone",
    ... ])
    >>> # cross the five raw features pairwise
    >>> features = ["initial", "medial", "nucleus", "coda", "tone"]
    >>> for first, second in itertools.combinations(features, 2):
    ...     long[f"{first}_{second}"] = (
    ...         long[first].astype(str) + "_" + long[second].astype(str)
    ...     )
    >>> pairs = [
    ...     f"{first}_{second}"
    ...     for first, second in itertools.combinations(features, 2)
    ... ]
    >>> # the crossed features of the source dialects and the raw
    ... # features of the destination dialects
    >>> source = long_to_wide(
    ...     long,
    ...     index="cid",
    ...     columns="did",
    ...     values=pairs,
    ...     aggfunc=lambda values: " ".join(values.dropna()),
    ...     fill_value="",
    ... )
    >>> dest = long_to_wide(
    ...     long,
    ...     index="cid",
    ...     columns="did",
    ...     values=features,
    ...     aggfunc=lambda values: " ".join(values.dropna()),
    ...     fill_value="",
    ... )
    >>> entropies = conditional_entropy(source, dest)
    >>> # normalize every destination column by the destination
    ... # dialect's conditional entropy of predicting itself, clip
    ... # negative excess uncertainties to zero, and zero the diagonal
    >>> values = entropies.to_numpy(copy=True)
    >>> values -= np.nan_to_num(values.diagonal(), nan=0.0)
    >>> values = np.clip(values, 0.0, None)
    >>> np.fill_diagonal(values, 0.0)
    >>> distances = pd.DataFrame(
    ...     (values + values.T) / 2,
    ...     index=entropies.index,
    ...     columns=entropies.columns,
    ... )
    >>> distances.shape
    (2, 2)
    """

    return _conditional_entropy(
        src,
        dest,
        n_features=n_features,
        n_targets=n_targets,
        n_jobs=1 if n_jobs is None else n_jobs,
    )

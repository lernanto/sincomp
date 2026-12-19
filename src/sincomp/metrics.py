# -*- coding: utf-8 -*-

"""Compute pairwise similarities and distances between dialects.

This module provides :func:`dialect_chi2_similarity` and
:func:`dialect_distances`, dispatching over the pairwise dialect
measures implemented in the private ``sincomp._internal.similarity``
module.
"""

__author__ = "黄艺华 <lernanto@foxmail.com>"


import numpy
import pandas

from ._internal.similarity import chi2, entropy


def _symmetrize(raw, swapped=None):
    """Average a directional matrix with its transposed counterpart.

    The pairwise measures are directional: comparing dialect set A
    with B does not generally yield the transpose of comparing B with
    A. To make the combined result independent of the order of the two
    tables, the result is averaged with its transposed counterpart.
    When `swapped` is ``None``, the counterpart is the transpose of
    `raw` itself, which holds when the two dialect sets are the same;
    otherwise `swapped` holds the result computed with the two tables
    exchanged.

    Parameters
    ----------
    raw : numpy.ndarray or pandas.DataFrame
        The matrix computed from ``(src, dest)``.
    swapped : numpy.ndarray or pandas.DataFrame or None, default=None
        The matrix computed from ``(dest, src)``, or ``None`` when the
        two tables are the same.

    Returns
    -------
    numpy.ndarray or pandas.DataFrame
        The averaged matrix with the type and labels of `raw`.
    """

    if isinstance(raw, pandas.DataFrame):
        values = raw.to_numpy()
        other = values.T if swapped is None else swapped.to_numpy().T
        return pandas.DataFrame(
            (values + other) * 0.5,
            index=raw.index,
            columns=raw.columns,
        )

    other = raw.T if swapped is None else swapped.T
    return (raw + other) * 0.5


def dialect_chi2_similarity(
    src: numpy.ndarray | pandas.DataFrame,
    dest: numpy.ndarray | pandas.DataFrame | None = None,
    n_features: int = 5,
    n_jobs: int | None = None,
):
    """Compute the pairwise chi-square similarities between dialects.

    Two dialects are similar when the pronunciations of one dialect
    predict the pronunciations of the other one well. The predictive
    power is measured by the normalized chi-square statistic over the
    co-occurrences of the phone segments of every dialect pair; the
    larger the value, the more similar the dialects.

    Parameters
    ----------
    src : numpy.ndarray or pandas.DataFrame
        Source dialect table with one row per character and one block
        of ``n_features`` columns per dialect holding the
        whitespace-separated phone transcriptions; empty strings mark
        missing values. A wide DataFrame carries the values in one
        ``(dialect, feature)`` column group per dialect.
    dest : numpy.ndarray or pandas.DataFrame, default=None
        Target dialect table in the same format as `src`; when
        ``None``, the similarities of `src` with itself are computed.
    n_features : int, default=5
        The number of features of each dialect. Only used with array
        inputs; a wide DataFrame input infers the number from its
        column groups.
    n_jobs : int, default=None
        Number of parallel jobs; ``None`` runs sequentially.

    Returns
    -------
    numpy.ndarray or pandas.DataFrame
        Similarity matrix of shape ``(n_src_dialects, n_dest_dialects)``;
        a DataFrame indexed and columned by the dialect IDs is returned
        for DataFrame inputs. The matrix is averaged with the
        transposed result of the comparison with `src` and `dest`
        exchanged, so it does not depend on the order of the two
        tables.

    Examples
    --------
    Compare two dialects, each represented by five phone features:

    >>> import numpy as np
    >>> from sincomp.metrics import dialect_chi2_similarity
    >>> features = np.array([
    ...     ["x", "∅", "u", "∅", "533", "ɦ", "u", "ɛ", "∅", "31"],
    ...     ["p", "∅", "u", "∅", "533", "ɓ", "∅", "ɛ", "∅", "31"],
    ...     ["ph", "u", "ə", "∅", "45", "ph", "∅", "u", "∅", "44"],
    ... ])
    >>> similarities = dialect_chi2_similarity(features, n_features=5)
    >>> similarities.shape
    (2, 2)
    """

    parallel = 1 if n_jobs is None else n_jobs
    return _symmetrize(
        chi2(src, dest, feature_num=n_features, parallel=parallel),
        None if dest is None else chi2(
            dest, src, feature_num=n_features, parallel=parallel
        ),
    )


def dialect_distances(
    src: numpy.ndarray | pandas.DataFrame,
    dest: numpy.ndarray | pandas.DataFrame | None = None,
    n_features: int = 5,
    metric: str = "entropy",
    n_jobs: int | None = None,
):
    """Compute the pairwise distances between dialects.

    Two dialects are close when the pronunciations of one dialect
    predict the pronunciations of the other one well. The predictive
    power is measured by the conditional entropy over the
    co-occurrences of the phone segments of every dialect pair, and
    converted into a distance where smaller values mean more similar
    dialects.

    Parameters
    ----------
    src : numpy.ndarray or pandas.DataFrame
        Source dialect table with one row per character and one block
        of ``n_features`` columns per dialect holding the
        whitespace-separated phone transcriptions; empty strings mark
        missing values. A wide DataFrame carries the values in one
        ``(dialect, feature)`` column group per dialect.
    dest : numpy.ndarray or pandas.DataFrame, default=None
        Target dialect table in the same format as `src`; when
        ``None``, the distances of `src` with itself are computed. The
        distance averages the two directional measures, so the result
        does not depend on the order of `src` and `dest`.
    n_features : int, default=5
        The number of features of each dialect. Only used with array
        inputs; a wide DataFrame input infers the number from its
        column groups.
    metric : str, default="entropy"
        The underlying measure; only ``"entropy"`` is currently
        supported, since the chi-square measure has no distance
        interpretation for dialect sets of different sizes.
    n_jobs : int, default=None
        Number of parallel jobs; ``None`` runs sequentially.

    Returns
    -------
    numpy.ndarray or pandas.DataFrame
        Distance matrix of shape ``(n_src_dialects, n_dest_dialects)``;
        the smaller the value, the more similar the dialects. A
        DataFrame indexed and columned by the dialect IDs is returned
        for DataFrame inputs. The matrix is averaged with the
        transposed result of the comparison with `src` and `dest`
        exchanged, so it does not depend on the order of the two
        tables.

    Raises
    ------
    ValueError
        If `metric` is not ``"entropy"``.

    Examples
    --------
    Compute the distances between two dialects, each represented by
    five phone features:

    >>> import numpy as np
    >>> from sincomp.metrics import dialect_distances
    >>> features = np.array([
    ...     ["x", "∅", "u", "∅", "533", "ɦ", "u", "ɛ", "∅", "31"],
    ...     ["p", "∅", "u", "∅", "533", "ɓ", "∅", "ɛ", "∅", "31"],
    ...     ["ph", "u", "ə", "∅", "45", "ph", "∅", "u", "∅", "44"],
    ... ])
    >>> distances = dialect_distances(features, n_features=5)
    >>> distances.shape
    (2, 2)
    """

    parallel = 1 if n_jobs is None else n_jobs

    if metric != "entropy":
        raise ValueError(f"invalid metric {metric!r}, expected 'entropy'.")

    # the conditional entropy is directional; average the result with
    # the transposed result of the comparison in the other direction
    return _symmetrize(
        entropy(src, dest, feature_num=n_features, parallel=parallel),
        None if dest is None else entropy(
            dest, src, feature_num=n_features, parallel=parallel
        ),
    )

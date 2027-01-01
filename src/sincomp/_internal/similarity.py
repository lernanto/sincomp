# -*- coding: utf-8 -*-

"""Compute prediction-based similarities and distances between dialects.

These measures compare dialects by how well the phonological
categories of one dialect predict those of another, rather than by requiring
their surface transcriptions to be identical. Rows in the input tables must
refer to aligned characters, and each dialect occupies a block of feature
columns. Feature values may contain whitespace-separated tokens; the feature
encoder treats each token as a binary presence indicator and L1-normalizes
non-empty rows. Repeated tokens count once; if a value has :math:`m` distinct
tokens, each encoded token is weighted :math:`1/m`. An empty string produces
an all-zero row, and NaN is not accepted as a missing-value marker.

``chi2`` compares every source feature with every target feature. For each
target feature it retains the largest standardized chi-square score over
source features, then averages these maxima over target features.
``conditional_entropy`` measures directional conditional entropy: for each
target feature it chooses
the source feature with the lowest conditional entropy, then sums those
minima over target features. Source and target feature counts are independent.

Observations enter the measures only through the co-occurrences of non-empty
values. A source feature without any observed value, or one that never
co-occurs with a destination feature, yields NaN scores for the dialect pairs
it cannot judge; the aggregations skip these unknown scores, and a dialect
pair whose every source feature is unknown is NaN. A destination feature
without any value contributes 0 to the score.

For a source feature and a target feature, ``chi2`` compares the observed
category co-occurrences :math:`O_{ij}` with the expected counts :math:`E_{ij}`
under independence. It uses Pearson's statistic and standardizes it by its
degrees of freedom:

.. math::

   \\chi^2 = \\sum_{i,j} \\frac{(O_{ij} - E_{ij})^2}{E_{ij}},
   \\qquad k = (r - 1)(c - 1),
   \\qquad z = \\frac{\\chi^2 - k}{\\sqrt{2k}}.

Here :math:`r` and :math:`c` are the source and target category counts.
For dialects :math:`a` and :math:`b`, the ``chi2`` score is

.. math::

   C_{a \\to b} = \\frac{1}{n_{\\mathrm{targets}}}
   \\sum_j \\max_i z(X_{a,i}, Y_{b,j}).

Feature combinations, when useful for reducing sparse observations, must be
constructed by the caller; this module compares the supplied columns and does
not construct combinations internally. Taking a maximum can favor inputs
with more source features, so scores from different source feature counts are
not directly comparable.

For source category :math:`X` and target category :math:`Y`,
``conditional_entropy`` uses

.. math::

   H(Y \\mid X) = \\sum_{x,y} P(x,y)\\,[-\\log P(y \\mid x)].

For dialects :math:`a` and :math:`b`, it computes this entropy for each source
feature :math:`X_{a,i}` and target feature :math:`Y_{b,j}`, takes the minimum
over source features for each target feature, and sums the minima:

.. math::

   H(Y_b \\mid X_a) = \\sum_j \\min_i H(Y_{b,j} \\mid X_{a,i}).

Lower values indicate less remaining uncertainty. In general,
:math:`H(Y_b \\mid X_a) \\ne H(Y_a \\mid X_b)`; callers that require a
symmetric matrix can use :math:`(H + H^T) / 2`.
"""

__author__ = '黄艺华 <lernanto@foxmail.com>'


import logging
import pandas
import numpy
import scipy.sparse
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.preprocessing import normalize
import joblib


def encode_features(features):
    """Encode whitespace-separated feature values as sparse binary vectors.

    Parameters
    ----------
    features : numpy.ndarray
        Two-dimensional string array. Empty strings represent missing values.

    Returns
    -------
    scipy.sparse.csr_matrix
        L1-normalized sparse feature vectors. An entirely empty input column
        is retained as one all-zero column.
    numpy.ndarray
        Number of encoded categories in each input column.

    Raises
    ------
    ValueError
        If the input is not a two-dimensional table with at least one column
        or contains missing values represented by NaN.
    TypeError
        If a feature value is not a string.
    """

    features = numpy.asarray(features, dtype=object)
    if features.ndim != 2 or features.shape[1] == 0:
        raise ValueError(
            "features must be a two-dimensional table with at least one column."
        )
    if pandas.isna(features).any():
        raise ValueError(
            "Feature tables must not contain missing values; use empty strings."
        )
    if not all(isinstance(value, str) for value in features.flat):
        raise TypeError("Every feature value must be a string.")

    logging.info("encoding features ...")
    encoder = CountVectorizer(
        lowercase=False,
        tokenizer=str.split,
        token_pattern=None,
        stop_words=None,
        binary=True,
        dtype=numpy.float32,
    )
    encoded = []
    categories = []
    for column in range(features.shape[1]):
        values = features[:, column].tolist()
        if not any(value.strip() for value in values):
            block = scipy.sparse.csr_matrix(
                (features.shape[0], 1),
                dtype=numpy.float32,
            )
        else:
            block = encoder.fit_transform(values).tocsr()
            block = normalize(block, norm="l1", axis=1, copy=False)
        encoded.append(block)
        categories.append(block.shape[1])

    features = scipy.sparse.hstack(encoded, format="csr")
    categories = numpy.asarray(categories)
    logging.info("done. totally %s features", features.shape[1])
    return features, categories

def freq2prob(freqs, limits):
    """Estimate the probabilities of the categories from their frequencies.

    Parameters
    ----------
    freqs : numpy.ndarray
        The frequencies of the categories, concatenated in the order of
        the category groups.
    limits : numpy.ndarray
        The boundaries of the category groups: ``limits[i]`` is the index
        of the first category of the ``i``-th group and ``limits[i + 1]``
        the index of the first category of the next group.

    Returns
    -------
    numpy.ndarray
        The probability of each category within its group. The
        probabilities of a group without any observation are all zero,
        so that a group without observations does not introduce
        undefined values into the computations.
    """

    probs = []
    for i in range(limits.shape[0] - 1):
        group = freqs[limits[i]:limits[i + 1]]
        total = numpy.sum(group)
        if total == 0:
            probs.append(numpy.zeros(group.shape[0], dtype=group.dtype))
        else:
            probs.append(group / total)
    return numpy.concatenate(probs)


def _chi2_block(
    features: scipy.sparse.csr_matrix,
    feature_categories: numpy.ndarray[int],
    feature_probs: numpy.ndarray[float],
    targets: scipy.sparse.csr_matrix,
    target_categories: numpy.ndarray[int],
    target_probs: numpy.ndarray[float],
) -> numpy.ndarray[float]:
    r"""Compute the standardized chi-square scores of one block.

    The observed category co-occurrences of one block of source
    features and one block of target features are compared with the
    expected counts under independence and standardized by the degrees
    of freedom. The statistic is rewritten so that only the observed
    co-occurrences enter the sum:
    :math:`\chi^2 = \sum_{i,j} (o_{ij} - e_{ij})^2 / e_{ij}
    = \sum_{i,j} o_{ij}^2 / e_{ij} - n` with
    :math:`e_{ij} = n p_i p_j`, hence
    :math:`\sum_{i,j} o_{ij}^2 / e_{ij}
    = \sum_{i,j} o_{ij}^2 / (n p_i p_j)`.

    Parameters
    ----------
    features : scipy.sparse.csr_matrix
        The L1-normalized category columns of the source dialects of
        one block, with the categories of each feature consecutive.
    feature_categories : numpy.ndarray of int
        The numbers of categories of each source feature of the block.
    feature_probs : numpy.ndarray of float
        The relative frequencies of the source categories,
        concatenated in the order of the features.
    targets : scipy.sparse.csr_matrix
        The L1-normalized category columns of the destination dialects
        of one block, with the categories of each feature consecutive.
    target_categories : numpy.ndarray of int
        The numbers of categories of each destination feature of the
        block.
    target_probs : numpy.ndarray of float
        The relative frequencies of the target categories,
        concatenated in the order of the features.

    Returns
    -------
    numpy.ndarray of float
        The standardized chi-square scores, of shape
        (n_src_dialects, n_dest_dialects). Pairs without any
        co-occurrence, with an unobserved category, or with vanishing
        degrees of freedom score NaN, and destination features without
        any value contribute 0.
    """

    logging.debug(
        f"features = {features}, feature categories = {feature_categories}, "
        f"feature probs = {feature_probs}, targets = {targets}, "
        f"target categories = {target_categories}, "
        f"target probs = {target_probs}"
    )

    freq = (features.T * targets).tocsc()
    # clip negative frequencies (abnormal values) to zero in place
    numpy.maximum(freq.data, 0, out=freq.data)
    # compute the expected counts of the nonzero terms in place in the
    # CSC structure; the terms are divided by the probabilities of
    # their target categories, expanded per element from the columns
    # they reside in. A nonzero co-occurrence implies an observed
    # target value with a positive probability, so the division is safe
    chisq = scipy.sparse.csc_matrix(
        (
            numpy.square(freq.data)
            / numpy.repeat(target_probs, numpy.diff(freq.indptr)),
            freq.indices,
            freq.indptr
        ),
        shape=freq.shape
    )

    # merge the target categories of each destination feature
    target_limits = numpy.concatenate([[0], numpy.cumsum(target_categories)])
    freq = numpy.column_stack([numpy.sum(
        freq[:, target_limits[i]:target_limits[i + 1]],
        axis=1
    ) for i in range(target_limits.shape[0] - 1)]).A
    chisq = numpy.column_stack([numpy.sum(
        chisq[:, target_limits[i]:target_limits[i + 1]],
        axis=1
    ) for i in range(target_limits.shape[0] - 1)]).A

    # categories with zero probability are unobserved; their terms are
    # undefined and recorded as NaN
    chisq = numpy.divide(
        chisq,
        feature_probs[:, None],
        out=numpy.full(chisq.shape, numpy.nan, dtype=chisq.dtype),
        where=feature_probs[:, None] != 0,
    )

    # merge the source categories of each source feature
    feature_limits = numpy.concatenate([[0], numpy.cumsum(feature_categories)])
    freq = numpy.stack([numpy.sum(
        freq[feature_limits[i]:feature_limits[i + 1]],
        axis=0
    ) for i in range(feature_limits.shape[0] - 1)])
    chisq = numpy.stack([numpy.sum(
        chisq[feature_limits[i]:feature_limits[i + 1]],
        axis=0
    ) for i in range(feature_limits.shape[0] - 1)])

    # obtain the chi-square values; pairs without any co-occurrence are
    # undefined and recorded as NaN
    chisq = numpy.divide(
        chisq,
        freq,
        out=numpy.full(freq.shape, numpy.nan, dtype=chisq.dtype),
        where=freq != 0,
    ) - freq

    # compute the degrees of freedom
    dof = numpy.outer(feature_categories - 1, target_categories - 1) \
        .astype(numpy.float32)
    # standardize the chi-square values toward the standard normal
    # distribution; a zero degrees of freedom (a feature with a single
    # value) makes the standardization undefined, recorded as NaN
    chisq = numpy.divide(
        chisq - dof,
        numpy.sqrt(2 * dof),
        out=numpy.full(dof.shape, numpy.nan, dtype=chisq.dtype),
        where=dof > 0,
    )

    # a destination dialect without any value of the feature has
    # nothing to predict; its contribution is 0
    target_marginal = numpy.asarray(targets.sum(axis=0)).ravel()
    target_totals = numpy.stack([numpy.sum(
        target_marginal[target_limits[i]:target_limits[i + 1]]
    ) for i in range(target_limits.shape[0] - 1)])
    chisq[:, target_totals == 0] = 0
    return chisq


def chi2(
    src: pandas.DataFrame | numpy.ndarray[str],
    dest: pandas.DataFrame | numpy.ndarray[str] | None = None,
    n_features: int = 5,
    n_targets: int | None = None,
    blocksize: tuple[int, int] = (100, 100),
    n_jobs: int = 1,
) -> pandas.DataFrame | numpy.ndarray[float]:
    r"""
    Compute the chi-square similarities between dialects.

    Two dialects are similar when the phonological categories of one
    dialect predict those of the other well, regardless of the actual
    phonetic values: when the characters read ``x`` by ``src`` are
    read ``y`` by ``dest`` without exception, and vice versa, the two
    dialects differ in phonetic value but agree in phonological
    category, and the statistic scores them as maximally similar.
    For each target feature, the strongest standardized chi-square
    association with any source feature is selected. The mean of these
    maxima over target features scores each source-target dialect pair.

    Parameters
    ----------
    src : pandas.DataFrame or numpy.ndarray of str
        The source dialects. A wide DataFrame carries the feature
        values of every dialect in one ``(dialect, feature)`` column
        group per dialect; feature combinations are preconstructed by the
        caller. A 2-D string array carries them in dialect-major order, with
        the value of dialect ``d`` and feature ``f`` at column
        ``d * n_features + f``.
    dest : pandas.DataFrame, numpy.ndarray of str or None, default=None
        The destination dialects, in the same format as ``src``. When
        ``None``, the similarities of ``src`` with itself are
        computed.
    n_features : int, default=5
        Number of source features per dialect for array inputs. DataFrame
        inputs infer this count from their column groups.
    n_targets : int or None, default=None
        Number of target features per dialect for array inputs. Required when
        ``dest`` is an array; a DataFrame destination infers this count from
        its column groups, which take precedence over the given value. If
        ``dest`` is ``None``, the source is compared with itself.
    blocksize : tuple of int, default=(100, 100)
        The numbers of source and destination dialects per block of
        the blockwise chi-square computation.
    n_jobs : int, default=1
        The number of parallel threads sharing the input matrices; the
        block kernels release the GIL in their sparse computations.

    Returns
    -------
    pandas.DataFrame or numpy.ndarray of float
        The pairwise chi-square similarities, of shape
        (n_src_dialects, n_dest_dialects); the larger the value, the
        more similar the dialects. A DataFrame indexed and columned by
        the dialect IDs is returned for DataFrame inputs.

    Raises
    ------
    ValueError
        If an array ``dest`` is supplied without ``n_targets``, if a feature
        count does not divide its table's columns, or if the tables have
        different numbers of rows.

    Notes
    -----
    The syllable-level co-occurrence frequencies are too sparse to
    support reliable estimates, so the caller can construct several
    features from the same characters. Each source feature is compared
    with each target feature; for every target, the maximum standardized
    chi-square score over source features is retained, and the target
    scores are averaged. Selecting a maximum can favor inputs with more
    source features, so scores from runs with different source feature
    counts are not directly comparable. Each chi-square statistic is
    standardized as
    :math:`(\chi^2 - \mathrm{dof}) / \sqrt{2 \cdot \mathrm{dof}}`,
    which approaches the standard normal distribution as the degrees of
    freedom grow, so the values of the different source-target feature
    pairs and dialect pairs stay comparable: the p-values of the
    strongly correlated dialects underflow to zero, while the
    standardized values do not.
    The score is directional in general: the maximum is taken over the
    source features for each target feature, so comparing two dialects
    in one direction is not the transpose of comparing them in the
    other direction.

    Pairs without enough observations score NaN: the standardized
    statistic is undefined when a feature has no observed value, when
    the two features never co-occur, or when a feature takes a single
    value so that the degrees of freedom vanish. The maxima skip these
    unknown scores, and a pair whose every source feature is unknown
    scores NaN. A destination feature without any value contributes 0
    to the mean.
    """

    if dest is None:
        dest = src
        n_targets = n_features

    if isinstance(src, pandas.DataFrame):
        index = src.columns.get_level_values(0).drop_duplicates()
        src_num = index.shape[0]
        if src_num == 0 or src.shape[1] % src_num:
            raise ValueError("Source DataFrame columns must form equal groups.")
        n_features = src.shape[1] // src_num
        src = src.values
    else:
        index = None
        if n_features <= 0 or src.shape[1] % n_features:
            raise ValueError(
                "n_features must be positive and divide the source columns."
            )
        src_num = src.shape[1] // n_features

    if isinstance(dest, pandas.DataFrame):
        columns = dest.columns.get_level_values(0).drop_duplicates()
        dest_num = columns.shape[0]
        if dest_num == 0 or dest.shape[1] % dest_num:
            raise ValueError("Target DataFrame columns must form equal groups.")
        n_targets = dest.shape[1] // dest_num
        dest = dest.values
    else:
        columns = None
        if n_targets is None:
            raise ValueError(
                "n_targets is required when dest is a NumPy array."
            )
        if n_targets <= 0 or dest.shape[1] % n_targets:
            raise ValueError(
                "n_targets must be positive and divide the target columns."
            )
        dest_num = dest.shape[1] // n_targets
    if src.shape[0] != dest.shape[0]:
        raise ValueError("src and dest must have the same number of rows.")

    logging.info(
        f"compute X2 for {src_num} x {dest_num} dialects, "
        f"characters = {src.shape[0]}, features = {n_features}, "
        f"targets = {n_targets}, "
        f"block size = {blocksize}, n_jobs = {n_jobs}"
    )

    features = numpy.swapaxes(
        src.reshape(src.shape[0], src_num, n_features),
        1,
        2,
    ).reshape(src.shape[0], -1)
    features, feature_categories = encode_features(features)
    feature_limits = numpy.concatenate([[0], numpy.cumsum(feature_categories)])
    # estimate the category probabilities from their frequencies
    feature_probs = freq2prob(features.sum(axis=0).A.flatten(), feature_limits)

    targets = numpy.swapaxes(
        dest.reshape(dest.shape[0], dest_num, n_targets),
        1,
        2,
    ).reshape(dest.shape[0], -1)
    targets, target_categories = encode_features(targets)
    target_limits = numpy.concatenate([[0], numpy.cumsum(target_categories)])
    target_probs = freq2prob(targets.sum(axis=0).A.flatten(), target_limits)

    # compute the chi-square scores of the blocks in parallel
    row_block = (src_num + blocksize[0] - 1) // blocksize[0]
    col_block = (dest_num + blocksize[1] - 1) // blocksize[1]

    logging.info(
        f"computing X2 for {n_features} x {n_targets} x {row_block} x "
        f"{col_block} blocks, block size = {blocksize} ..."
    )

    chisq = numpy.zeros((src_num, dest_num), dtype=numpy.float32)

    count = 0
    for target_feature in range(n_targets):
        target_base = target_feature * dest_num
        tc = target_categories[target_base:target_base + dest_num]
        tl = target_limits[target_base:target_base + dest_num + 1]
        # the running maximum score of each dialect pair over the
        # source features of this target feature; initialized to NaN
        # so that unknown blocks can be skipped by fmax below
        best = numpy.full_like(chisq, numpy.nan)

        for source_feature in range(n_features):
            feature_base = source_feature * src_num
            fc = feature_categories[feature_base:feature_base + src_num]
            fl = feature_limits[feature_base:feature_base + src_num + 1]

            gen = joblib.Parallel(
                n_jobs=n_jobs, prefer="threads", return_as="generator"
            )(
                joblib.delayed(_chi2_block)(
                    features[
                        :, fl[j]:fl[min(j + blocksize[0], fl.shape[0] - 1)]
                    ],
                    fc[j:j + blocksize[0]],
                    feature_probs[
                        fl[j]:fl[min(j + blocksize[0], fl.shape[0] - 1)]
                    ],
                    targets[
                        :, tl[k]:tl[min(k + blocksize[1], tl.shape[0] - 1)]
                    ],
                    tc[k:k + blocksize[1]],
                    target_probs[
                        tl[k]:tl[min(k + blocksize[1], tl.shape[0] - 1)]
                    ]
                ) for j in range(0, src_num, blocksize[0])
                for k in range(0, dest_num, blocksize[1])
            )

            for block_index, scores in enumerate(gen):
                row = block_index // col_block * blocksize[0]
                col = block_index % col_block * blocksize[1]
                row_end = min(row + blocksize[0], src_num)
                col_end = min(col + blocksize[1], dest_num)
                # fmax skips NaN: an unknown source feature does not
                # take part in the maximum, and a dialect pair whose
                # every source feature is unknown stays NaN
                best[row:row_end, col:col_end] = numpy.fmax(
                    best[row:row_end, col:col_end],
                    scores,
                )

                count += 1
                if count % 10 == 0:
                    logging.info(f"finished {count} blocks")

        # accumulate the maxima of the target features; the final score
        # of a dialect pair is their mean over the target features
        chisq += best
        logging.info(f"done. finished {count} blocks")

    chisq /= n_targets

    return chisq if index is None and columns is None \
        else pandas.DataFrame(chisq, index=index, columns=columns)


def _conditional_entropy_block(
    features: scipy.sparse.csr_matrix,
    feature_limits: numpy.ndarray[int],
    targets: scipy.sparse.csr_matrix,
    target_limits: numpy.ndarray[int]
) -> numpy.ndarray[float]:
    r"""Compute the conditional entropies of one block of dialect pairs.

    The conditional entropy of the target feature ``Y`` given the
    source feature ``X`` is the expectation
    :math:`H(Y \mid X) = \mathbb{E}[-\log P(Y \mid X)]`. The entropies
    are computed from the co-occurrence frequencies of the encoded
    categories without forming the conditional probabilities, using
    the identity :math:`P(y \mid x)\,(-\log P(y \mid x)) =
    (f(x, y) \log f(x) - f(x, y) \log f(x, y)) / f(x)` to reduce
    the computation to sparse sums.

    Parameters
    ----------
    features : scipy.sparse.csr_matrix
        The L1-normalized category columns of the source dialects of
        one block, with the categories of each feature consecutive.
    feature_limits : numpy.ndarray of int
        The boundaries of the source features: ``feature_limits[i]``
        is the index of the first category of the ``i``-th feature.
    targets : scipy.sparse.csr_matrix
        The L1-normalized category columns of the destination dialects
        of one block, with the categories of each feature consecutive.
    target_limits : numpy.ndarray of int
        The boundaries of the destination features.

    Returns
    -------
    numpy.ndarray of float
        The conditional entropies, of shape
        (n_src_dialects * n_features, n_dest_dialects * n_targets), in
        dialect-major order. Pairs without any co-occurrence score
        NaN, and destination features without any value contribute 0.
    """

    # the co-occurrence frequencies and their f * log f terms
    freq = (features.T @ targets).tocsc()
    # clip negative frequencies to zero in place before taking the
    # logarithm, then drop the explicit zeros it would leave behind.
    numpy.maximum(freq.data, 0, out=freq.data)
    freq.eliminate_zeros()
    entropy = scipy.sparse.csc_matrix(
        (freq.data * numpy.log(freq.data), freq.indices, freq.indptr),
        shape=freq.shape
    )

    # merge the target categories of each destination feature by
    # summing the co-occurrence frequencies over the columns of the
    # feature
    freq = numpy.asarray(numpy.column_stack([numpy.sum(
        freq[:, target_limits[i]:target_limits[i + 1]],
        axis=1
    ) for i in range(target_limits.shape[0] - 1)]))
    entropy = numpy.asarray(numpy.column_stack([numpy.sum(
        entropy[:, target_limits[i]:target_limits[i + 1]],
        axis=1
    ) for i in range(target_limits.shape[0] - 1)]))

    # the logarithms of the merged feature frequencies minus those of
    # the co-occurrence frequencies
    feature_entropy = numpy.where(freq == 0, 0, freq * numpy.log(freq))
    entropy = feature_entropy - entropy

    # merge the source categories of each source feature by summing
    # the rows of the feature
    freq = numpy.stack([numpy.sum(
        freq[feature_limits[i]:feature_limits[i + 1]],
        axis=0
    ) for i in range(feature_limits.shape[0] - 1)])
    entropy = numpy.stack([numpy.sum(
        entropy[feature_limits[i]:feature_limits[i + 1]],
        axis=0
    ) for i in range(feature_limits.shape[0] - 1)])

    # divide the frequency logarithms by the total sample frequency to
    # obtain the conditional entropies; combinations without any
    # co-occurrence are undefined and recorded as NaN
    entropy = numpy.divide(
        entropy,
        freq,
        out=numpy.full(freq.shape, numpy.nan, dtype=entropy.dtype),
        where=freq != 0,
    )

    # a destination dialect without any value of the feature has
    # nothing to predict; its conditional entropy is 0
    target_marginal = numpy.asarray(targets.sum(axis=0)).ravel()
    target_totals = numpy.stack([numpy.sum(
        target_marginal[target_limits[i]:target_limits[i + 1]]
    ) for i in range(target_limits.shape[0] - 1)])
    entropy[:, target_totals == 0] = 0

    # NaN is the documented result of pairs without any observation;
    # only negative or infinite entropies indicate a real anomaly
    invalid = numpy.count_nonzero(~(numpy.isnan(entropy) | (entropy >= 0)))
    if invalid > 0:
        logging.warning(f"{invalid}/{entropy.size} invalid conditional entropy")

    return entropy


def conditional_entropy(
    src: pandas.DataFrame | numpy.ndarray[str],
    dest: pandas.DataFrame | numpy.ndarray[str] | None = None,
    n_features: int = 5,
    n_targets: int | None = None,
    blocksize: tuple[int, int] = (100, 100),
    n_jobs: int = 1,
) -> pandas.DataFrame | numpy.ndarray[float]:
    r"""
    Compute the conditional entropies between dialects.

    One dialect predicts another when its phonological categories
    determine those of the other, whatever the actual phonetic values
    are. The conditional entropy
    :math:`H(Y \mid X) = \mathbb{E}[-\log P(Y \mid X)]` scores this
    predictive power: the smaller the entropy, the more
    similar the dialects. The score is one-directional,
    :math:`H(Y \mid X) \ne H(X \mid Y)`, and its
    symmetrization, when desired, is up to the caller.

    Parameters
    ----------
    src : pandas.DataFrame or numpy.ndarray of str
        The source dialects. A wide DataFrame carries the feature
        values of every dialect in one ``(dialect, feature)`` column
        group per dialect; these features are preconstructed by the caller.
        A 2-D string array carries them in dialect-major order, with the value
        of dialect ``d`` and feature ``f`` at column ``d * n_features + f``.
    dest : pandas.DataFrame, numpy.ndarray of str or None, default=None
        The destination dialects, in the same format as ``src``. When
        ``None``, the similarities of ``src`` with itself are
        computed.
    n_features : int, default=5
        Number of source features per dialect for array inputs. DataFrame
        inputs infer this count from their column groups.
    n_targets : int or None, default=None
        Number of target features per dialect for array inputs. Required when
        ``dest`` is an array; a DataFrame destination infers this count from
        its column groups, which take precedence over the given value. If
        ``dest`` is ``None``, the source is compared with itself.
    blocksize : tuple of int, default=(100, 100)
        The numbers of source and destination dialects per block of
        the blockwise entropy computation.
    n_jobs : int, default=1
        The number of parallel threads sharing the input matrices; the
        block kernels release the GIL in their sparse computations.

    Returns
    -------
    pandas.DataFrame or numpy.ndarray of float
        The pairwise conditional entropies, of shape
        (n_src_dialects, n_dest_dialects); the smaller the value, the
        more similar the dialects. A DataFrame indexed and columned by
        the dialect IDs is returned for DataFrame inputs.

    Raises
    ------
    ValueError
        If an array ``dest`` is supplied without ``n_targets``, if a feature
        count does not divide its table's columns, or if the tables have
        different numbers of rows.

    Notes
    -----
    The syllable-level estimate of :math:`P(Y \mid X)` is too sparse to
    support reliable estimates, so the caller can construct several
    features from the same characters, e.g. a feature combining the
    initial and the tone. Each destination feature is predicted from
    every source feature: the destination initial, for example, may fail
    to be predicted by the source initial alone while the source initial
    and tone together do, as when the mergers of the source initials are
    split by the tone categories. The conditional entropy of each
    destination feature takes the minimum over all the source features,
    since a source feature not corresponding to the destination feature
    may predict it better, and the entropies of the destination features
    are summed into the score of the dialect pair.
    The score is directional: the minimum is taken over the source
    features for each destination feature, so comparing two dialects in
    one direction is not the transpose of comparing them in the other
    direction.

    Pairs without any co-occurring observation score NaN: the conditional
    entropy is undefined when the source and the destination features
    never co-occur. The minima skip these unknown scores, and a dialect
    pair whose every source feature is unknown for a destination feature
    scores NaN. A destination feature without any value contributes 0 to
    the sum.
    """

    if dest is None:
        dest = src
        n_targets = n_features

    if isinstance(src, pandas.DataFrame):
        index = src.columns.get_level_values(0).drop_duplicates()
        src_num = index.shape[0]
        if src_num == 0 or src.shape[1] % src_num:
            raise ValueError("Source DataFrame columns must form equal groups.")
        n_features = src.shape[1] // src_num
        src = src.values
    else:
        index = None
        if n_features <= 0 or src.shape[1] % n_features:
            raise ValueError(
                "n_features must be positive and divide the source columns."
            )
        src_num = src.shape[1] // n_features

    if isinstance(dest, pandas.DataFrame):
        columns = dest.columns.get_level_values(0).drop_duplicates()
        dest_num = columns.shape[0]
        if dest_num == 0 or dest.shape[1] % dest_num:
            raise ValueError("Target DataFrame columns must form equal groups.")
        n_targets = dest.shape[1] // dest_num
        dest = dest.values
    else:
        columns = None
        if n_targets is None:
            raise ValueError(
                "n_targets is required when dest is a NumPy array."
            )
        if n_targets <= 0 or dest.shape[1] % n_targets:
            raise ValueError(
                "n_targets must be positive and divide the target columns."
            )
        dest_num = dest.shape[1] // n_targets
    if src.shape[0] != dest.shape[0]:
        raise ValueError("src and dest must have the same number of rows.")

    logging.info(
        f"compute conditional entropy for {src_num} sources "
        f"{dest_num} destinations, characters = {src.shape[0]}, "
        f"features = {n_features}, targets = {n_targets}, "
        f"block size = {blocksize}, n_jobs = {n_jobs}"
    )

    features = src
    # Encode the preconstructed source feature combinations.
    features, feature_categories = encode_features(features)
    feature_limits = numpy.concatenate([[0], numpy.cumsum(feature_categories)])

    # encode the destination features
    targets, target_categories = encode_features(dest)
    target_limits = numpy.concatenate([[0], numpy.cumsum(target_categories)])

    # compute the conditional entropies from the source features to the
    # targets
    row_block = (src_num + blocksize[0] - 1) // blocksize[0]
    col_block = (dest_num + blocksize[1] - 1) // blocksize[1]

    logging.info(
        f"computing conditional entropy for {row_block} x {col_block} blocks, "
        f"block size = {blocksize} ..."
    )

    feature_block = blocksize[0] * n_features
    target_block = blocksize[1] * n_targets
    gen = joblib.Parallel(
        n_jobs=n_jobs, prefer="threads", return_as="generator"
    )(
        joblib.delayed(_conditional_entropy_block)(
            features[:, feature_limits[i]:feature_limits[min(
                i + feature_block,
                feature_limits.shape[0] - 1
            )]],
            feature_limits[i:i + feature_block + 1] - feature_limits[i],
            targets[:, target_limits[j]:target_limits[min(
                j + target_block,
                target_limits.shape[0] - 1
            )]],
            target_limits[j:j + target_block + 1] - target_limits[j]
        ) for i in range(0, feature_limits.shape[0] - 1, feature_block)
        for j in range(0, target_limits.shape[0] - 1, target_block)
    )

    # start from zeros so that a block missed by the loop above shows
    # up as an exact zero instead of uninitialized memory
    ent = numpy.zeros((src_num, dest_num), dtype=numpy.float32)
    for i, e in enumerate(gen):
        row = i // col_block * blocksize[0]
        col = i % col_block * blocksize[1]

        # merge the conditional entropies of the multiple features and
        # targets of one dialect pair: each destination feature takes
        # the minimum conditional entropy over all the source feature
        # combinations, then the entropies are summed over the
        # destination features
        ent[row:row + blocksize[0], col:col + blocksize[1]] = numpy.sum(
            numpy.nanmin(
                e.reshape(
                    min(blocksize[0], ent.shape[0] - row),
                    n_features,
                    min(blocksize[1], ent.shape[1] - col),
                    n_targets
                ),
                axis=1
            ),
            axis=-1
        )

        if (i + 1) % 10 == 0:
            logging.info(f"finished {i + 1} blocks")

    logging.info(f"done. finished {i + 1} blocks")
    return ent if index is None and columns is None \
        else pandas.DataFrame(ent, index=index, columns=columns)

def normalize_sim(sim):
    '''正则化相似度矩阵到取值 [-1, 1] 区间的对称阵'''

    # 和转置取平均构造对称阵
    sim = (sim + sim.T) / 2
    # 除以对角线元素的平方根缩放到 [-1, 1] 区间，前提是对角线元素的相似度最大
    d = numpy.sqrt(numpy.diagonal(sim))
    sim /= d[:, None]
    sim /= d[None, :]

    # 如果有元素异常超出 [-1, 1] 区间，强制裁剪到 [-1, 1]
    overflow = numpy.count_nonzero((sim < -1) | (sim > 1))
    if overflow > 1:
        logging.warning('{}/{} similarity out of [-1, 1], clip'.format(
            overflow,
            sim.size
        ))
        sim = numpy.clip(sim, -1, 1)

    return sim

def sim2dist(sim):
    '''
    相似度矩阵转换成距离矩阵.

    假设相似阵的元素是欧氏空间向量的内积 sij = xi * xj，
    因此 dij^2 = (xi - xj)^2 = xi^2 + xj^2 - 2xi * xj = sii + sjj - 2sij
    '''

    d2 = numpy.diagonal(sim)
    d2 = -2 * sim + d2[:, None] + d2[None, :]

    # 有少量元素 < 0 是由于计算相似度的时候取近似导致的，强制为0
    minus = numpy.count_nonzero(d2 < 0)
    if minus > 0:
        logging.warning('{}/{} distance square < 0, clip to 0'.format(
            minus,
            d2.size
        ))
        d2 = numpy.maximum(d2, 0)

    return numpy.sqrt(d2)

def dist2sim(dist):
    '''距离矩阵转换成相似度矩阵'''

    max_sqrt = numpy.sqrt(numpy.max(dist, axis=0))
    return 1 - dist / max_sqrt[:, None] / max_sqrt[None, :]



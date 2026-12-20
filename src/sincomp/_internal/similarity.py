# -*- coding: utf-8 -*-

"""
计算方言之间的预测相似度.

如果 A 方言的音类能很大程度预测 B 方言的音类，表明 A 方言到 B 方言单向的相似度高。
"""

__author__ = '黄艺华 <lernanto@foxmail.com>'


import itertools
import logging
import pandas
import numpy
import scipy.sparse
import scipy.cluster.hierarchy
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
import joblib


def cross_features(data, column=5):
    r"""Construct the cross features of all pairwise feature combinations.

    Parameters
    ----------
    data : numpy.ndarray of str
        The wide feature table, of shape (n_characters,
        n_dialects * column); the value of dialect ``d`` and feature
        ``f`` is at column ``d * column + f``.
    column : int, default=5
        The number of features of each dialect.

    Returns
    -------
    numpy.ndarray of str
        The cross features, of shape (n_characters, n_dialects,
        $n_{\mathrm{combinations}}$), where
        $n_{\mathrm{combinations}} = column \cdot (column - 1) / 2$,
        and combination ``k`` concatenates the values of the two
        features of ``itertools.combinations(range(column), 2)[k]``.

    Notes
    -----
    The source and the destination tables of a similarity measure are
    crossed in the same combination order, so that each combination
    of a source dialect pairs with the same combination of the
    destination dialect.
    """

    logging.info('constructing cross features ...')
    features = []
    for i, j in itertools.combinations(range(column), 2):
        features.append(
            data[:, numpy.arange(i, data.shape[1], column)] \
                + data[:, numpy.arange(j, data.shape[1], column)]
        )

    features = numpy.stack(features, axis=2)
    logging.info('done. totally {} cross features'.format(features.shape[2]))
    return features

def encode_features(features):
    '''特征 one-hot 编码'''

    logging.info('encoding features ...')

    # 为了让编码器正常工作，先补全缺失特征
    encoder = OneHotEncoder(
        sparse_output=True,
        dtype=numpy.float32,
        handle_unknown='ignore'
    )
    features = encoder.fit(
        SimpleImputer(
            missing_values='',
            strategy='most_frequent'
        ).fit_transform(features)
    ).transform(features)

    categories = numpy.asarray([len(c) for c in encoder.categories_])

    logging.info('done. totally {} features'.format(features.shape[1]))
    return features, categories

def freq2prob(freqs, limits):
    '''根据出现频次估算概率'''

    return numpy.concatenate(
        [freqs[limits[i]:limits[i + 1]] \
            / numpy.sum(freqs[limits[i]:limits[i + 1]]) \
            for i in range(limits.shape[0] - 1)]
    )

def chi2_block(
    features,
    feature_categories,
    feature_probs,
    targets,
    target_categories,
    target_probs
):
    '''
    分块计算卡方.

    x2 = sum((o - e)^2 / e) = sum(o^2 / e) + n
    其中 e = n * pi * pj，因此 sum(o^2 / e) = sum(o^2 / n / pi / pj)
    = 1/n sum(1/pi * sum(o^2 / pj))
    只需要计算求和中观察数 o 非零的项，因此也只需处理对应的概率 pj
    '''

    logging.debug('features = {}, feature categories = {} feature probs = {}, targets = {}, target categories = {}, target probs = {}'.format(
        features,
        feature_categories,
        feature_probs,
        targets,
        target_categories,
        target_probs
    ))

    freq = features.T * targets
    chisq = scipy.sparse.csr_matrix(freq)
    # 利用 CSR 矩阵的内部结构，只计算非0项的期望数
    chisq.data = numpy.square(chisq.data) / target_probs[chisq.indices]

    # 按列归并目标取值
    target_limits = numpy.concatenate([[0], numpy.cumsum(target_categories)])
    freq = numpy.column_stack([numpy.sum(
        freq[:, target_limits[i]:target_limits[i + 1]],
        axis=1
    ) for i in range(target_limits.shape[0] - 1)]).A
    chisq = numpy.column_stack([numpy.sum(
        chisq[:, target_limits[i]:target_limits[i + 1]],
        axis=1
    ) for i in range(target_limits.shape[0] - 1)]).A

    chisq /= feature_probs[:, None]

    # 按行归并特征取值
    feature_limits = numpy.concatenate([[0], numpy.cumsum(feature_categories)])
    freq = numpy.stack([numpy.sum(
        freq[feature_limits[i]:feature_limits[i + 1]],
        axis=0
    ) for i in range(feature_limits.shape[0] - 1)])
    chisq = numpy.stack([numpy.sum(
        chisq[feature_limits[i]:feature_limits[i + 1]],
        axis=0
    ) for i in range(feature_limits.shape[0] - 1)])

    # 得到真正的卡方值
    chisq = chisq / freq - freq

    # 计算自由度
    dof = numpy.outer(feature_categories - 1, target_categories - 1) \
        .astype(numpy.float32)
    # 标准化卡方值使之接近标准正态分布
    return (chisq - dof) / numpy.sqrt(2 * dof)

def chi2(
    src: pandas.DataFrame | numpy.ndarray[str],
    dest: pandas.DataFrame | numpy.ndarray[str] | None = None,
    feature_num: int = 5,
    blocksize: tuple[int, int] = (100, 100),
    parallel: int = 1
) -> pandas.DataFrame | numpy.ndarray[float]:
    r"""
    Compute the chi-square similarities between dialects.

    Two dialects are similar when the phonological categories of one
    dialect predict those of the other well, regardless of the actual
    phonetic values: when the characters read ``x`` by ``src`` are
    read ``y`` by ``dest`` without exception, and vice versa, the two
    dialects differ in phonetic value but agree in phonological
    category, and the statistic scores them as maximally similar.
    The co-occurrence of the values of one feature combination of
    ``src`` and of the same combination of ``dest`` feeds the test,
    and the mean of the standardized chi-square statistics over all
    pairwise feature combinations scores the similarity of the two
    dialects.

    Parameters
    ----------
    src : pandas.DataFrame or numpy.ndarray of str
        The source dialects. A wide DataFrame carries the feature
        values of every dialect in one ``(dialect, feature)`` column
        group per dialect; a 2-D string array carries them in
        dialect-major order, the values of dialect ``d`` and feature
        ``f`` at column ``d * feature_num + f``.
    dest : pandas.DataFrame, numpy.ndarray of str or None, default=None
        The destination dialects, in the same format as ``src``. When
        ``None``, the similarities of ``src`` with itself are
        computed.
    feature_num : int, default=5
        The number of features of each dialect. Only used with array
        inputs; a DataFrame input infers the number from its column
        groups.
    blocksize : tuple of int, default=(100, 100)
        The numbers of source and destination dialects per block of
        the blockwise chi-square computation.
    parallel : int, default=1
        The number of parallel jobs.

    Returns
    -------
    pandas.DataFrame or numpy.ndarray of float
        The pairwise chi-square similarities, of shape
        (n_src_dialects, n_dest_dialects); the larger the value, the
        more similar the dialects. A DataFrame indexed and columned by
        the dialect IDs is returned for DataFrame inputs.

    Notes
    -----
    The syllable-level co-occurrence frequencies are too sparse to
    support reliable estimates, so the syllables are split into
    features and every pairwise feature combination is tested
    separately: the co-occurrence of the values of one combination of
    ``src`` and of the same combination of ``dest`` yields one
    chi-square statistic. The statistic is standardized as
    $(\chi^2 - \mathrm{dof}) / \sqrt{2 \cdot \mathrm{dof}}$, which
    approaches the standard normal distribution as the degrees of
    freedom grow, so the values of the different combinations and
    dialect pairs stay comparable: the p-values of the strongly
    correlated dialects underflow to zero, while the standardized
    values do not.
    The chi-square test is symmetric in its two inputs, and the score
    preserves the symmetry: ``src`` and ``dest`` are crossed into the
    same feature combinations in the same order, and the mean over
    the combinations is taken.
    """

    if dest is None:
        dest = src

    if isinstance(src, pandas.DataFrame):
        # 从传入的 DataFrame 推导方言数和特征数，要求方言按顺序排列，且特征数量和顺序都相同
        index = src.columns.get_level_values(0).drop_duplicates()
        src_num = index.shape[0]
        feature_num = src.shape[1] // src_num
        src = src.values
    else:
        index = None
        src_num = src.shape[1] // feature_num

    if isinstance(dest, pandas.DataFrame):
        columns = dest.columns.get_level_values(0).drop_duplicates()
        dest_num = columns.shape[0]
        dest = dest.values
    else:
        columns = None
        dest_num = dest.shape[1] // feature_num

    logging.info(
        f'compute X2 for {src_num} x {dest_num} dialects, '
        f'characters = {src.shape[0]}, features = {feature_num}, '
        f'block size = {blocksize}, parallel = {parallel}'
    )

    # 特征交叉
    if feature_num > 1:
        features = cross_features(src, feature_num)
        feature_column = features.shape[2]
        features = numpy.swapaxes(features, 1, 2).reshape(features.shape[0], -1)
    else:
        features = src
        feature_column = 1

    # 特征 one-hot 编码
    features, feature_categories = encode_features(features)
    feature_limits = numpy.concatenate([[0], numpy.cumsum(feature_categories)])
    # 根据特征的出现频率估算概率
    feature_probs = freq2prob(features.sum(axis=0).A.flatten(), feature_limits)

    if dest is None:
        targets = features
        target_categories = feature_categories
        target_limits = feature_limits
        target_probs = feature_probs
    else:
        # 由于卡方统计的对称性，对预测目标做和特征相同处理
        if feature_num > 1:
            targets = cross_features(dest, feature_num)
            targets = numpy.swapaxes(targets, 1, 2).reshape(targets.shape[0], -1)
        else:
            targets = dest

        targets, target_categories = encode_features(targets)
        target_limits = numpy.concatenate([[0], numpy.cumsum(target_categories)])
        target_probs = freq2prob(targets.sum(axis=0).A.flatten(), target_limits)

    # 分块并行计算特征到目标的卡方
    row_block = (src_num + blocksize[0] - 1) // blocksize[0]
    col_block = (dest_num + blocksize[1] - 1) // blocksize[1]

    logging.info(
        f"computing X2 for {feature_column} x {row_block} x "
        f"{col_block} blocks, block size = {blocksize} ..."
    )

    chisq = numpy.zeros((src_num, dest_num), dtype=numpy.float32)

    count = 0
    for i in range(feature_column):
        feature_base = i * src_num
        target_base = i * dest_num
        fc = feature_categories[feature_base:feature_base + src_num]
        fl = feature_limits[feature_base:feature_base + src_num + 1]
        tc = target_categories[target_base:target_base + dest_num]
        tl = target_limits[target_base:target_base + dest_num + 1]

        gen = joblib.Parallel(n_jobs=parallel)(
            joblib.delayed(chi2_block)(
                features[:, fl[j]:fl[min(j + blocksize[0], fl.shape[0] - 1)]],
                fc[j:j + blocksize[0]],
                feature_probs[fl[j]:fl[min(j + blocksize[0], fl.shape[0] - 1)]],
                targets[:, tl[k]:tl[min(k + blocksize[1], tl.shape[0] - 1)]],
                tc[k:k + blocksize[1]],
                target_probs[tl[k]:tl[min(k + blocksize[1], tl.shape[0] - 1)]]
            ) for j in range(0, src_num, blocksize[0]) \
                for k in range(0, dest_num, blocksize[1])
        )

        for j, ch in enumerate(gen):
            row = j // col_block * blocksize[0]
            col = j % col_block * blocksize[1]
            chisq[row:row + blocksize[0], col:col + blocksize[1]] += ch

            count += 1
            if count % 10 == 0:
                logging.info(f'finished {count} blocks')

        logging.info(f'done. finished {count} blocks')

    # 取多组特征卡方的均值
    if feature_column > 1:
        chisq /= feature_column

    return chisq if index is None and columns is None \
        else pandas.DataFrame(chisq, index=index, columns=columns)

def _entropy(
    features: scipy.sparse.csr_matrix,
    feature_limits: numpy.ndarray[int],
    targets: scipy.sparse.csr_matrix,
    target_limits: numpy.ndarray[int]
) -> numpy.ndarray[float]:
    """
    计算稀疏特征矩阵到目标矩阵的条件熵

    Parameters:
        features: 源方言编码的特征稀疏矩阵
        feature_limits: 表明特征矩阵中特征边界的数组
        targets: 目标方言编码的目标稀疏矩阵
        target_limits: 表明目标矩阵中目标边界的数组

    Returns:
        entropy: 每个特征到每个目标的条件熵矩阵

    X 到 Y 的条件熵是条件概率 P(Y|X) 的期望 H(Y|X) = E[-log P(Y|X)]。
    本函数通过构造 X 和 Y 的共现矩阵来计算 H(Y|X)，因为
    P(Y|X) * -log P(y|x) = f(x, y) / f(x) * -log f(x, y) / f(x)
    = (f(x, y) * log f(x) - f(x, y) * log f(x, y)) / f(x)
    不直接计算 P(Y|X)，而是使用稀疏矩阵计算一些中间值来减少计算量。
    """

    # 计算共现频次及其对数
    freq = features.T @ targets
    entropy = scipy.sparse.csc_matrix(freq)
    entropy.data = numpy.where(
        entropy.data == 0,
        0,
        entropy.data * numpy.log(entropy.data)
    )

    # 对共现矩阵的列分组求和，把目标不同取值的频次归并在一起
    freq = numpy.asarray(numpy.column_stack([numpy.sum(
        freq[:, target_limits[i]:target_limits[i + 1]],
        axis=1
    ) for i in range(target_limits.shape[0] - 1)]))
    entropy = numpy.asarray(numpy.column_stack([numpy.sum(
        entropy[:, target_limits[i]:target_limits[i + 1]],
        axis=1
    ) for i in range(target_limits.shape[0] - 1)]))

    # 计算特征频次的对数，然后减去共现频次的对数
    feature_entropy = numpy.where(freq == 0, 0, freq * numpy.log(freq))
    entropy = feature_entropy - entropy

    # 对共现矩阵的行分组求和，把特征不同取值的频次归并在一起
    freq = numpy.stack([numpy.sum(
        freq[feature_limits[i]:feature_limits[i + 1]],
        axis=0
    ) for i in range(feature_limits.shape[0] - 1)])
    entropy = numpy.stack([numpy.sum(
        entropy[feature_limits[i]:feature_limits[i + 1]],
        axis=0
    ) for i in range(feature_limits.shape[0] - 1)])

    # 频次对数除以样本总频次，得到真正的条件熵
    entropy /= freq
    invalid = numpy.count_nonzero(~(numpy.isfinite(entropy) & (entropy >= 0)))
    if invalid > 0:
        logging.warning(f'{invalid}/{entropy.size} invalid conditional entropy')

    return entropy

def entropy(
    src: pandas.DataFrame | numpy.ndarray[str],
    dest: pandas.DataFrame | numpy.ndarray[str] | None = None,
    feature_num: int = 5,
    blocksize: tuple[int, int] = (100, 100),
    parallel: int = 1
) -> pandas.DataFrame | numpy.ndarray[float]:
    r"""
    Compute the conditional entropies between dialects.

    One dialect predicts another when its phonological categories
    determine those of the other, whatever the actual phonetic values
    are. The conditional entropy
    $H(s_{dest} \mid s_{src}) = \mathbb{E}[-\log P(s_{dest} \mid s_{src})]$
    scores this predictive power: the smaller the entropy, the more
    similar the dialects. The score is one-directional,
    $H(s_{dest} \mid s_{src}) \ne H(s_{src} \mid s_{dest})$, and its
    symmetrization, when desired, is up to the caller.

    Parameters
    ----------
    src : pandas.DataFrame or numpy.ndarray of str
        The source dialects. A wide DataFrame carries the feature
        values of every dialect in one ``(dialect, feature)`` column
        group per dialect; a 2-D string array carries them in
        dialect-major order, the values of dialect ``d`` and feature
        ``f`` at column ``d * feature_num + f``.
    dest : pandas.DataFrame, numpy.ndarray of str or None, default=None
        The destination dialects, in the same format as ``src``. When
        ``None``, the similarities of ``src`` with itself are
        computed.
    feature_num : int, default=5
        The number of features of each dialect. Only used with array
        inputs; a DataFrame input infers the number from its column
        groups.
    blocksize : tuple of int, default=(100, 100)
        The numbers of source and destination dialects per block of
        the blockwise entropy computation.
    parallel : int, default=1
        The number of parallel jobs.

    Returns
    -------
    pandas.DataFrame or numpy.ndarray of float
        The pairwise conditional entropies, of shape
        (n_src_dialects, n_dest_dialects); the smaller the value, the
        more similar the dialects. A DataFrame indexed and columned by
        the dialect IDs is returned for DataFrame inputs.

    Notes
    -----
    The syllable-level estimate of $P(s_{dest} \mid s_{src})$ is too
    sparse to support reliable estimates, so the syllables are split
    into features and the destination features are predicted
    separately.
    For each destination feature, the source feature combinations
    serve as the conditions: the destination initial, for example,
    may fail to be predicted by the source initial alone while the
    initial and the tone together do, as when the mergers of the
    source initials are split by the tone categories. The conditional
    entropy of each destination feature takes the minimum over all
    the source feature combinations, since a combination not
    containing the same feature of the source may predict the
    destination feature better, and the entropies of the destination
    features are summed into the score of the dialect pair.
    """

    if dest is None:
        dest = src

    if isinstance(src, pandas.DataFrame):
        index = src.columns.get_level_values(0).drop_duplicates()
        src_num = index.shape[0]
        feature_num = src.shape[1] // src_num
        src = src.values
    else:
        index = None
        src_num = src.shape[1] // feature_num

    if isinstance(dest, pandas.DataFrame):
        columns = dest.columns.get_level_values(0).drop_duplicates()
        dest_num = columns.shape[0]
        dest = dest.values
    else:
        columns = None
        dest_num = dest.shape[1] // feature_num

    logging.info(
        f'compute conditional entropy for {src_num} sources '
        f'{dest_num} destinations, characters = {src.shape[0]}, '
        f'features = {feature_num}, block size = {blocksize}, parallel = {parallel}'
    )

    # 特征交叉
    if feature_num > 1:
        features = cross_features(src, feature_num)
        feature_column = features.shape[2]
        features = features.reshape(features.shape[0], -1)
    else:
        features = src
        feature_column = 1

    # 特征 one-hot 编码
    features, feature_categories = encode_features(features)
    feature_limits = numpy.concatenate([[0], numpy.cumsum(feature_categories)])

    # 预测目标编码
    targets, target_categories = encode_features(dest)
    target_limits = numpy.concatenate([[0], numpy.cumsum(target_categories)])

    # 计算特征到目标的条件熵
    row_block = (src_num + blocksize[0] - 1) // blocksize[0]
    col_block = (dest_num + blocksize[1] - 1) // blocksize[1]

    logging.info(
        f'computing conditional entropy for {row_block} x {col_block} blocks, '
        f'block size = {blocksize} ...'
    )

    # compute the joint entropy block by block, optionally in
    # parallel; the block indices run over the boundaries of the
    # encoded features, so the loop bounds are the numbers of the
    # encoded feature columns, not the columns of the raw string
    # table: the source features are crossed into feature_column
    # combinations per dialect before encoding, giving
    # src_num * feature_column of them, while src.shape[1] only
    # counts src_num * feature_num
    feature_block = blocksize[0] * feature_column
    target_block = blocksize[1] * feature_num
    gen = joblib.Parallel(n_jobs=parallel)(
        joblib.delayed(_entropy)(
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
        ) for i in range(0, feature_limits.shape[0] - 1, feature_block) \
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
            numpy.min(
                e.reshape(
                    min(blocksize[0], ent.shape[0] - row),
                    feature_column,
                    min(blocksize[1], ent.shape[1] - col),
                    feature_num
                ),
                axis=1
            ),
            axis=-1
        )

        if (i + 1) % 10 == 0:
            logging.info(f'finished {i + 1} blocks')

    logging.info(f'done. finished {i + 1} blocks')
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



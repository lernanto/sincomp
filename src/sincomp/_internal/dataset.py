# -*- coding: utf-8 -*-

"""
汉语方言读音数据集

当前支持读取：
    - 北京大学《漢語方音字彙》的方言数据，见：https://github.com/lexibank/beidazihui
    - 小学堂汉字古今音资料库的现代方言数据，见：https://xiaoxue.iis.sinica.edu.tw/ccrdata/
    - 汉字音典的现代方言数据，见：https://mcpdict.sourceforge.io/
    - 中国语言资源保护工程采录展示平台的方言数据，见：https://zhongguoyuyan.cn/
"""

__author__ = '黄艺华 <lernanto@foxmail.com>'


import collections.abc
import csv
import functools
import io
import json
import logging
import numpy
import opencc
import operator
import os
import pandas
import retry
import threading
import time
import typing
import urllib.error
import urllib.request
import zipfile

from sklearn.neighbors import KNeighborsClassifier

from . import preprocessing
from .auxiliary import intern


logger = logging.getLogger(__name__)
if not logger.hasHandlers():
    logger.addHandler(logging.StreamHandler())


try:
    import selenium.common.exceptions
    import selenium.webdriver
    import selenium.webdriver.chrome.options
    import selenium.webdriver.common.by
except ImportError:
    logger.warning('''selenium not installed, to use full functionality, install it with
        pip install selenium''')


def predict_group(
    features: pandas.DataFrame | numpy.ndarray,
    labels: pandas.Series | numpy.ndarray[str]
) -> pandas.Series | numpy.ndarray[str]:
    """
    使用 KNN 算法根据经纬度信息预测方言区

    Parameters:
        features: 作为预测特征的方言点信息
        labels: 从原始信息中提取的方言区信息，无法获取方言区的为空字符串

    Returns:
        predict: 带预测的方言区信息，已知的方言区保持不变，其余使用 KNN 预测
    """

    predict = labels.copy()

    mask = numpy.all(numpy.isfinite(features), axis=1)
    predict[mask & labels.isna()] = KNeighborsClassifier().fit(
        features[mask & labels.notna()],
        labels[mask & labels.notna()]
    ).predict(features[mask & labels.isna()])

    return predict


@retry.retry(exceptions=urllib.error.URLError, tries=3, delay=1)
def download_and_extract(
    output: str,
    url: str,
    subpath: str | list[str] | None = None
) -> None:
    """
    Download a zip archive and extract files under a given subpath.

    Parameters
    ----------
    output : str
        Local directory where extracted files are saved.
    url : str
        URL of the zip archive to download.
    subpath : str or list of str, default=None
        Subdirectory prefix of the files to extract, given either as a
        ``/``-separated string or as a list of path components. If None,
        all files below the top-level directory are extracted.

    Notes
    -----
    The first path component of a GitHub archive zip is ``{repo}-{branch}``
    and is skipped. Files matching ``subpath`` starting from the second
    component are extracted into ``output``, preserving relative paths
    below ``subpath``.
    """

    logger.info(f"downloading {url} ...")

    if subpath is None:
        subpath = []
    elif isinstance(subpath, str):
        subpath = subpath.split("/") if subpath else []

    with urllib.request.urlopen(url) as res:
        with zipfile.ZipFile(io.BytesIO(res.read())) as zf:
            os.makedirs(output, exist_ok=True)
            logger.info(f"extracting files to {output} ...")

            for info in zf.infolist():
                # the first path component is {repo}-{branch}, skip it
                path = info.filename.split("/")
                if (
                    not info.is_dir()
                    and len(path) > len(subpath) + 1
                    and path[1:len(subpath) + 1] == subpath
                ):
                    logger.info(f"extracting {info.filename} ...")
                    rel_path = os.path.join(
                        *[output] + path[len(subpath) + 1:]
                    )
                    os.makedirs(os.path.dirname(rel_path), exist_ok=True)
                    with open(rel_path, "wb") as of:
                        of.write(zf.read(info))

    logger.info("done.")


# canonical order of the feature value columns of the pronunciation
# data
_FEATURE_COLUMNS = (
    "initial", "medial", "nucleus", "coda", "tone", "final",
    "pronunciation",
)
_BASIC_COLUMNS = ["did", "cid", "character", *_FEATURE_COLUMNS]


class Dataset:
    """
    数据集基类
    """

    def __init__(
        self,
        data: pandas.DataFrame | None = None,
        name: str = "unnamed",
        description: str | None = None,
        empty_value: str | None = "∅",
    ):
        """Initialize a dialect dataset.

        Parameters
        ----------
        data : pandas.DataFrame or None, default=None
            Long-form dialect pronunciation data.
        name : str, default="unnamed"
            Dataset name.
        description : str or None, default=None
            Dataset description.
        empty_value : str or None, default="∅"
            Placeholder for zero segments. Use None or an empty string to
            leave parsed zero segments unmarked.
        """

        if data is not None:
            # the table is held as is, with only the columns really
            # provided by the data; the feature value columns missing
            # from it are derived on demand from the recorded final or
            # pronunciation columns when the data of a dialect is
            # accessed
            self._data = pandas.DataFrame(data)

        else:
            self._data = None

        # per-dialect columns seeded from the raw data, extended with
        # the columns derived from them and the joined view columns
        # on demand
        self._view = {}

        # string-sharing caches of the view columns: the cid and
        # character columns each hold their own cache, the feature
        # columns share one; other columns are not interned
        self._cid_cache = {}
        self._character_cache = {}
        self._feature_cache = {}

        self.name = str(name)
        self.description = description
        self._empty_value = empty_value

    @functools.cached_property
    def dialect_ids(self) -> list[str]:
        """
        返回所有方言 ID

        Returns:
            dialect_ids: 方言 ID 列表
        """

        return [] if self._data is None \
            else self._data['did'].drop_duplicates().tolist()

    @functools.cached_property
    def dialects(self) -> pandas.DataFrame:
        """
        返回数据集的方言点信息

        Returns:
            dialects: 方言信息表，每行为一个方言点，以方言 ID 为索引
        """

        return pandas.DataFrame(index=self.dialect_ids)

    @functools.cached_property
    def characters(self) -> pandas.DataFrame:
        """
        Return the character information of the dataset.

        Returns
        -------
        characters : pandas.DataFrame
            Table of the characters, one row per character, indexed by
            character ID and sorted by it. If the raw data has no
            character ID column, written characters are used as IDs.
        """

        tables = []
        for did in self.dialect_ids:
            data = self._get_raw_data(did)
            if "cid" not in data:
                data = data.assign(cid=data["character"])
            if "character" not in data:
                data = data.assign(character=pandas.NA)
            tables.append(data[["cid", "character"]])

        data = pandas.concat(tables, ignore_index=True) \
            if tables else pandas.DataFrame(columns=["cid", "character"])

        return data[["cid", "character"]] \
            .groupby("cid", sort=True, dropna=True).first()

    def _get_raw_data(self, did: str) -> pandas.DataFrame:
        """
        Return the raw pronunciation data of a dialect.

        Parameters
        ----------
        did : str
            ID of the dialect whose data to return.

        Returns
        -------
        data : pandas.DataFrame
            Table of the dialect pronunciation data, holding only the
            columns really provided by the data.
        """

        if self._data is None:
            raise KeyError(did)

        data = self._data[self._data["did"] == did]
        identity = "cid" if "cid" in data else "character"
        if identity not in data:
            raise KeyError("cid")

        return data[data[identity].notna()]

    def _intern(self, name: str, column: pandas.Series) -> pandas.Series:
        """
        Return the column with its distinct strings mapped to shared
        string objects.

        Equal strings are replaced by one shared object per distinct
        value, held by a per-name-group cache of the dataset, so the
        strings are shared across the columns and dialects of the
        dataset and the memory holds one string object per distinct
        value instead of one per cell. The ``cid`` and ``character``
        columns each use their own cache, the feature columns share
        one cache, and other columns are returned unchanged. Missing
        values pass through unchanged.

        Parameters
        ----------
        name : str
            Name of the column.
        column : pandas.Series
            The column whose strings to share.

        Returns
        -------
        column : pandas.Series
            The column holding the shared string objects, or the
            unchanged column when it does not participate in the
            sharing.
        """

        if name == "cid":
            cache = self._cid_cache
        elif name == "character":
            cache = self._character_cache
        elif name in _FEATURE_COLUMNS:
            cache = self._feature_cache
        else:
            return column

        out = intern(column.to_numpy(dtype=object), cache)
        return pandas.Series(out, index=column.index, name=column.name)

    def _get_view(
        self, did: str, col: str | list[str]
    ) -> pandas.Series | pandas.DataFrame:
        """
        Return raw columns and the derived character identity and
        pronunciation columns of a dialect.

        The columns of each dialect are held by a per-dialect table in
        ``self._view``, seeded from the raw data of the dialect, which
        holds only the columns really provided by the data. A column
        missing from the table is computed on demand and stored back
        into it, so that later accesses reuse it:

        - a missing ``did`` is copied from the requested dialect ID
        - a missing ``cid`` is copied from ``character``
        - a missing ``character`` is looked up by ``cid`` in
          :attr:`characters`
        - the medial, nucleus and coda columns are split from the
          recorded final column first, and from the pronunciation
          column when the table holds no final column
        - the initial and tone columns are split from the
          pronunciation column
        - the final column is joined from the segment columns, which
          are split from the pronunciation column when they are
          missing
        - the pronunciation column is joined from the initial, final
          and tone columns, a final column missing from the table
          being joined first

        Parameters
        ----------
        did : str
            ID of the dialect whose columns to return.
        col : str or list of str
            Name of the column to return, or names of the columns to
            return as a table.

        Returns
        -------
        column : pandas.Series or pandas.DataFrame
            The requested column as a Series for a single column name,
            or the requested columns as a table in order for a list of
            column names.

        Raises
        ------
        KeyError
            If the raw data has neither a ``cid`` nor a ``character``
            column, or if a requested column is unknown.
        """

        columns = [col] if isinstance(col, str) else list(col)
        view = self._view.get(did)
        if view is None:
            view = self._get_raw_data(did).copy(deep=False)
            for name in view.columns:
                view[name] = self._intern(name, view[name])
            self._view[did] = view

        selected = {}
        for name in columns:
            if name not in view:
                if name == "did":
                    view[name] = did

                elif name == "cid":
                    view[name] = self._intern(name, view["character"])

                elif name == "character":
                    view[name] = self._intern(
                        name,
                        view["cid"].map(self.characters["character"])
                    )

                elif name in ("medial", "nucleus", "coda"):
                    # split from the recorded final column first, and
                    # from the pronunciation column when the table
                    # holds no final column; the other segments split
                    # from the same source are stored along with it
                    if "final" in view:
                        final_values = view["final"]
                        if self._empty_value:
                            segments = preprocessing.parse_final(final_values) \
                                .replace("", self._empty_value)
                            # A placeholder final marks all three segments
                            # as zero, not just the missing parse results.
                            segments.loc[
                                final_values.eq(self._empty_value).fillna(False),
                                :
                            ] = self._empty_value
                        else:
                            segments = preprocessing.parse_final(final_values)
                        for part in segments.columns:
                            if part not in view:
                                view[part] = self._intern(
                                    part, segments[part]
                                )

                    elif "pronunciation" in view:
                        segments = preprocessing.parse_syllable(
                            view["pronunciation"]
                        )
                        if self._empty_value:
                            segments = segments.replace("", self._empty_value)
                        for part in segments.columns:
                            if part not in view:
                                view[part] = self._intern(
                                    part, segments[part]
                                )

                elif name in ("initial", "tone"):
                    # split from the pronunciation column; the segments
                    # split along with it are stored as well
                    if "pronunciation" in view:
                        segments = preprocessing.parse_syllable(
                            view["pronunciation"]
                        )
                        if self._empty_value:
                            segments = segments.replace("", self._empty_value)
                        for part in segments.columns:
                            if part not in view:
                                view[part] = self._intern(
                                    part, segments[part]
                                )

                elif name == "final":
                    # join the segment columns, split from the
                    # pronunciation column when they are missing; the
                    # segments split along with it are stored as well,
                    # so pronunciation is split at most once
                    if "pronunciation" in view and any(
                        part not in view
                        for part in ("medial", "nucleus", "coda")
                    ):
                        segments = preprocessing.parse_syllable(
                            view["pronunciation"]
                        )
                        if self._empty_value:
                            segments = segments.replace("", self._empty_value)
                        for part in segments.columns:
                            if part not in view:
                                view[part] = self._intern(
                                    part, segments[part]
                                )

                    if all(
                        part in view
                        for part in ("medial", "nucleus", "coda")
                    ):
                        covered = [
                            view[part].mask(
                                view[part] == self._empty_value, ""
                            )
                            if self._empty_value else view[part]
                            for part in ("medial", "nucleus", "coda")
                        ]
                        view[name] = self._intern(
                            name,
                            covered[0].str.cat(covered[1:])
                        ).rename(name)

                elif name == "pronunciation":
                    # join the initial, final and tone columns; a final
                    # column missing from the table is joined from the
                    # segment columns first
                    if "final" not in view:
                        self._get_view(did, "final")

                    if all(
                        part in view
                        for part in ("initial", "final", "tone")
                    ):
                        covered = [
                            view[part].mask(
                                view[part] == self._empty_value, ""
                            )
                            if self._empty_value else view[part]
                            for part in ("initial", "final", "tone")
                        ]
                        view[name] = self._intern(
                            name,
                            covered[0].str.cat(covered[1:])
                        ).rename(name)

                if name not in view and name in _FEATURE_COLUMNS:
                    view[name] = pandas.Series(
                        pandas.NA, index=view.index, dtype=object
                    )

                if name not in view:
                    raise KeyError(name) from None

            selected[name] = view[name]

        if isinstance(col, str):
            return selected[col]

        return pandas.DataFrame(selected)

    def get_data(self, did: str) -> pandas.DataFrame:
        """
        Return the pronunciation data of a dialect.

        The basic columns are always returned in canonical order.
        Missing pronunciation columns are derived from the recorded
        columns where possible and otherwise filled with missing values.

        Parameters
        ----------
        did : str
            ID of the dialect whose data to return.

        Returns
        -------
        data : pandas.DataFrame
            Table of the dialect pronunciation data, with the basic
            columns followed by the dataset-specific columns in their
            raw-data order.

        Raises
        ------
        KeyError
            If the raw data has neither a ``cid`` nor a ``character``
            column, or if the requested dialect ID is unknown.
        """

        self._get_view(did, _BASIC_COLUMNS)
        data = self._view[did].copy()
        extensions = [
            name for name in data.columns if name not in _BASIC_COLUMNS
        ]

        return data[_BASIC_COLUMNS + extensions]

    @property
    def data(self) -> pandas.DataFrame:
        """
        Return the pronunciation data of all dialects.

        Returns
        -------
        data : pandas.DataFrame
            The long-form table merging the data of all dialects, with
            the basic columns followed by dataset-specific columns.

        Notes
        -----
        The data of each dialect is fetched by :meth:`get_data`, in
        which the view columns are joined per dialect on demand and
        cached. Since joining is relatively expensive and the table of
        all dialects may be large, access individual columns through
        :meth:`__getitem__` whenever possible.
        """

        try:
            return pandas.concat(
                [self.get_data(did) for did in self.dialect_ids],
                ignore_index=True
            )
        except ValueError:
            # no dialect data, return an empty table with all columns
            return pandas.DataFrame(columns=_BASIC_COLUMNS)

    def items(self):
        """
        依次访问每个方言点的数据
        """

        for did in self.dialect_ids:
            yield did, self.get_data(did)

    def iterrows(self):
        """
        Iterate over the records of each dialect, one row at a time.
        """

        for data in self:
            for r in data.iterrows():
                yield r

    def select(self, dids: list[str] | None = None):
        """
        从数据集中筛选方言

        Parameters:
            dids: 保留的方言 ID 列表，为空时保留全部方言

        Returns:
            output: 筛选后的数据集，只包含指定的方言
        """

        dialect_ids = self.dialect_ids
        if dids is None:
            # 保留所有方言，创建包含所有方言的新数据集是为了转换数据集类型
            dids = dialect_ids

        else:
            # 保证筛选的方言 ID 都在数据集中
            for i in dids:
                if i not in dialect_ids:
                    raise KeyError(i)

        return LinkDataset(dids, [self] * len(dids), self.name)

    def sample(self, *args, **kwargs):
        """
        从数据集随机抽样部分方言

        Parameters:
            args, kwargs: 透传给 pandas.Serires.sample 用于抽样方言

        Returns:
            output: 包含抽样方言的数据集
        """

        return self.select(self.dialects.sample(*args, **kwargs).index)

    def shuffle(
        self,
        random_state: numpy.random.RandomState | int | None = None
    ):
        """
        随机打乱数据集中方言的顺序

        Parameters:
            random_state: 用于控制打乱结果

        Returns:
            output: 内容相同的数据集，但方言的顺序随机打乱了
        """

        dids = numpy.asarray(self.dialect_ids)
        numpy.random.RandomState(random_state).shuffle(dids)
        return self.select(dids)

    def to_wide(
        self,
        index: str = "did",
        values: str | collections.abc.Sequence[str] | None = None,
        aggfunc: str | collections.abc.Callable = "join",
        fill_value: typing.Any = None,
        sort: bool = True,
    ) -> pandas.DataFrame:
        """Pivot the pronunciation data of all dialects into a wide table.

        The data is fetched from the per-dialect views directly, so the
        long-form table of all dialects is never materialized. Duplicate
        row-column combinations are collapsed with ``aggfunc`` first,
        then the remaining unique cells are placed into the wide table
        with vectorized indexing, which scales better than
        :func:`sincomp.preprocessing.long_to_wide`. The cid values are
        assumed to be present, and samples without one cannot be
        aligned and are dropped.

        Parameters
        ----------
        index : str, default="did"
            Column used for the output row index, either ``"did"`` or
            ``"cid"``. The other one is used for the output column
            groups, and the value names fill the second column-index
            level.
        values : str, sequence of str or None, default=None
            View column or columns to pivot, either raw columns or
            the identity and pronunciation columns derived by
            :meth:`_get_view`. When ``None``, every view column
            except ``did`` and ``cid`` is pivoted, enumerated from
            the first dialect.
        aggfunc : str or callable, default="join"
            Aggregation function for duplicate row-column
            combinations. It is truly applied only to groups holding
            more than one sample: a single-sample group keeps the
            sample unchanged and a group holding no value yields a
            missing value, so the function must return the sample
            itself for a single sample and a missing value for a
            group holding no value. Pandas built-in aggregation functions
            or function names can be used as long as they satisfy
            the constraint. ``"join"`` is a special one joining the
            duplicate values with a space, skipping the missing ones;
            a group holding no value joins to a missing value.
        fill_value : Any or None, default=None
            Value marking the cells without a usable value: the
            row-column combinations absent from the data, the samples
            holding no value, and the duplicate groups aggregating to
            a missing value. ``None`` keeps the missing value instead
            of filling them.
        sort : bool, default=True
            Whether to sort the row index and the column groups.

        Returns
        -------
        wide : pandas.DataFrame
            Wide-form table holding one row per ``index`` value and
            one column group per value of the other key.

        Raises
        ------
        KeyError
            If ``index`` is not ``"did"`` or ``"cid"``, or if a value
            column cannot be computed for some dialect.

        Examples
        --------
        >>> import pandas
        >>> from sincomp._internal.dataset import Dataset
        >>> # samples of 火 (0024), 把 (0028) and 数 (0107) taken
        >>> # from the test-suite mock data
        >>> dataset = Dataset(pandas.DataFrame([
        ...     ("08533", "0024", "火", "x", "533"),
        ...     ("08533", "0028", "把", "p", "533"),
        ...     ("23C57", "0024", "火", "ɦ", "31"),
        ...     ("23C57", "0028", "把", "ɓ", "31"),
        ...     ("23C57", "0028", "把", "ɓ", "31"),
        ...     ("23C57", "0107", "数", "θ", "24"),
        ... ], columns=["did", "cid", "character", "initial", "tone"]))
        >>> dataset.to_wide(index="did", values=["initial", "tone"])
        cid      0024         0028           0107
              initial tone initial   tone initial tone
        did
        08533       x  533       p    533     NaN  NaN
        23C57       ɦ   31     ɓ ɓ  31 31       θ   24
        """

        if index not in ("did", "cid"):
            raise KeyError(index)

        columns = "cid" if index == "did" else "did"
        dialect_ids = list(self.dialect_ids)
        if sort:
            dialect_ids.sort()

        if values is None:
            # the default pivots every view column except the identity
            # keys did and cid, enumerated from the first dialect
            if dialect_ids:
                values = [
                    name for name in self.get_data(dialect_ids[0])
                    if name not in ("did", "cid")
                ]

            else:
                values = []

        else:
            values = [values] if isinstance(values, str) else list(values)

        # absent combinations keep the missing value unless the caller
        # fills them; the string columns of the output infer the str
        # dtype of pandas, whose missing value is NaN
        if fill_value is None:
            fill_value = numpy.nan

        # the column groups of every dialect share the cid column, so
        # its values are encoded into global integer codes first, while
        # the did values need no encoding for they are constant per
        # dialect
        keys = [
            self._get_view(did, "cid").to_numpy(dtype=object)
            for did in dialect_ids
        ]
        if keys:
            codes, cids = pandas.factorize(numpy.concatenate(keys))
        else:
            codes = numpy.array([], dtype=numpy.int64)
            cids = numpy.array([], dtype=object)

        if sort:
            order = numpy.argsort(cids, kind="stable")
            cids = cids[order]
            ranks = numpy.empty(order.shape, dtype=numpy.int64)
            ranks[order] = numpy.arange(order.size)
            # missing keys are encoded as -1 and keep the sentinel
            valid = codes >= 0
            codes = numpy.where(valid, ranks[numpy.maximum(codes, 0)], -1)

        # the wide table holds one column per cid and value combination,
        # so each dialect fills a contiguous block of columns (when the
        # index is did) or rows (when the index is cid); the cells
        # absent from the data or without a usable value keep the fill
        # value
        n_values = len(values)
        offsets = numpy.arange(n_values)
        if index == "did":
            mat = numpy.full(
                (len(dialect_ids), len(cids) * n_values),
                fill_value,
                dtype=object,
            )
        else:
            mat = numpy.full(
                (len(cids), len(dialect_ids) * n_values),
                fill_value,
                dtype=object,
            )

        # the rare duplicate cid values of each dialect are collapsed
        # with aggfunc, then the unique cells are placed at once
        start = 0
        cid_index = None
        for j, did in enumerate(dialect_ids):
            stop = start + keys[j].size
            key_codes = codes[start:stop]
            # a missing cid is encoded as -1 by the factorize above,
            # and such a sample cannot be aligned to any column; its
            # negative code would wrap around to the last column block
            # by the negative indexing below, so it is excluded from
            # the placement. The raw data loading already drops these
            # samples, the check here is only a safeguard
            keep = key_codes >= 0
            start = stop

            if not keep.any():
                continue

            view = self._get_view(did, ["cid", *values])
            dup = view["cid"].duplicated(keep=False).to_numpy() & keep
            if dup.any():
                if aggfunc == "join":
                    # join the duplicate values with a space, skipping
                    # the missing ones; a group holding no value joins
                    # to a missing value rather than an empty string
                    def aggregator(sample):
                        sample = sample.dropna()
                        if sample.empty:
                            return pandas.NA

                        return " ".join(sample.astype(str))

                else:
                    aggregator = aggfunc

                if cid_index is None:
                    cid_index = pandas.Index(cids)

                view = pandas.concat(
                    [
                        view.loc[~dup],
                        view.loc[dup].groupby(
                            "cid", sort=False, as_index=False
                        )[values].agg(aggregator),
                    ],
                    ignore_index=True,
                )
                key_codes = cid_index.get_indexer(
                    view["cid"].to_numpy(dtype=object)
                )
                keep = key_codes >= 0

            if not keep.all():
                view = view.loc[keep]
                key_codes = key_codes[keep]

            sample = view[values].to_numpy(dtype=object)
            # a duplicate group holding no value aggregates to a
            # missing value, and a sample holding a missing value is
            # placed as it is; such cells are skipped so they keep the
            # fill value the matrix is initialized with, like the
            # combinations absent from the data. The view columns are
            # cached objects of the dataset, so the sample array may
            # share their storage and must not be overwritten
            valid = ~pandas.isna(sample)
            cells = key_codes[:, None] * n_values + offsets
            if not valid.all():
                if index == "did":
                    mat[j, cells[valid]] = sample[valid]

                else:
                    rows, cols = numpy.broadcast_arrays(
                        key_codes[:, None],
                        (offsets + j * n_values)[None, :],
                    )
                    mat[rows[valid], cols[valid]] = sample[valid]

            elif index == "did":
                mat[j, cells] = sample

            else:
                mat[key_codes[:, None], j * n_values + offsets] = sample

        row_index = pandas.Index(
            dialect_ids if index == "did" else cids, name=index
        )
        col_keys = cids if index == "did" else dialect_ids
        if n_values == 1:
            col_index = pandas.Index(col_keys, name=columns)

        else:
            col_index = pandas.MultiIndex.from_product(
                (col_keys, values), names=[columns, None]
            )

        return pandas.DataFrame(mat, index=row_index, columns=col_index)

    def __len__(self) -> int:
        """
        返回数据集包含的方言数
        """

        return len(self.dialect_ids)

    def __iter__(self):
        return (data for _, data in self.items())

    def __getitem__(
        self,
        key: str | list[str]
    ) -> pandas.Series | pandas.DataFrame:
        """
        Access a column or several columns of the pronunciation data.

        Raw columns and the view identity and pronunciation columns can
        be accessed this way. Only requested columns are accessed. The
        columns of each dialect are fetched through :meth:`_get_view`,
        which derives missing columns on demand, and the per-dialect
        columns are concatenated into the result.

        Parameters
        ----------
        key : str or list of str
            Name of the column to access, or a list of column names to
            access several columns at once.

        Returns
        -------
        column : pandas.Series or pandas.DataFrame
            The selected column for a single column name, or the
            selected columns as a table for a list of column names.

        Raises
        ------
        KeyError
            If any of the column names neither exists in the data nor
            can be joined from the columns held by it.

        Notes
        -----
        The pronunciation data of a single dialect is accessed through
        :meth:`get_data`, and dialect selection is done through
        :meth:`select`.
        """

        columns = [key] if isinstance(key, str) else list(key)

        if not self.dialect_ids:
            return pandas.DataFrame(columns=_BASIC_COLUMNS)[key]

        tables = [self._get_view(did, columns) for did in self.dialect_ids]
        output = pandas.concat(tables, ignore_index=True)

        return output[key] if isinstance(key, str) else output

    def __getattr__(self, name):
        if not name.startswith('_') and hasattr(pandas.DataFrame, name):
            return getattr(self.data, name)

        else:
            raise(AttributeError(
                f'{repr(type(self).__name__)} object has no attribute {repr(name)}',
                name=name,
                obj=self
            ))

    def __repr__(self):
        return f'<{type(self).__name__} {self.name} {len(self)}>'

    def __str__(self):
        if self._data is not None:
            return str(self._data)
        elif len(self) <= 1:
            return str(self.data)
        else:
            return repr(self)

    def __add__(self, other):
        """
        把另一个数据集追加到本数据集后面

        Parameters:
            other: 另一个数据集

        Returns:
            output: 新数据集，包含的方言依次为两个原始数据集的方言
        """

        bases = pandas.concat(
            [self.select()._bases, other.select()._bases],
            axis=0
        )
        return LinkDataset(bases.index, bases, 'chained')


class LinkDataset(Dataset):
    """
    从基础数据集选择指定的方言点得到的数据集

    因不保存真实的数据，只维护方言 ID 到基础数据集的链接，故名
    """

    def __init__(
        self,
        dialect_ids: list[str],
        bases: list[Dataset],
        name: str | None = None
    ):
        """
        Parameters:
            dialect_ids: 包含的方言 ID 列表
            bases: 每个方言 ID 对应的基础数据集
            name: 数据集名称
        """

        super().__init__(name=name)
        self._bases = pandas.Series(bases, index=dialect_ids)

    def _get_raw_data(self, did) -> pandas.DataFrame:
        return self._bases[did]._get_raw_data(did)

    def get_data(self, did: str) -> pandas.DataFrame:
        # delegate to the base dataset, reusing its cached view table
        return self._bases[did].get_data(did)

    def _get_view(
        self, did: str, col: str | list[str]
    ) -> pandas.Series | pandas.DataFrame:
        # delegate to the base dataset, reusing its cached view columns
        return self._bases[did]._get_view(did, col)

    def get_data(self, did: str) -> pandas.DataFrame:
        # delegate to the base dataset, reusing its cached view table
        return self._bases[did].get_data(did)

    @property
    def dialect_ids(self) -> list[str]:
        return self._bases.index.tolist()

    @functools.cached_property
    def dialects(self) -> pandas.DataFrame:
        """
        合并所有基础数据集的方言点信息，再选择本数据集的方言点
        """

        dialects = pandas.concat(
            [d.dialects for d in self._bases.drop_duplicates()],
            axis=0
        )
        return dialects[~dialects.index.duplicated(keep='first')] \
            .loc[self._bases.index]

    @functools.cached_property
    def characters(self) -> pandas.DataFrame:
        """
        合并所有基础数据据的字信息

        由于不同数据集的字编码往往不同，合并不同编码体系的字信息是未定义的
        """

        chars = pandas.concat(
            [d.characters for d in self._bases.drop_duplicates()],
            axis=0
        )
        return chars[~chars.index.duplicated(keep='first')]

    def select(self, dids: list[str] | None = None) -> Dataset:
        """
        对链接数据集的进一步操作是直接链接到基础数据集，而不是本数据集
        """

        return LinkDataset(self._bases.index, self._bases, self.name) if dids is None \
            else LinkDataset(dids, self._bases[dids], self.name)


class FileDataset(Dataset):
    """
    基于文件的数据集

    数据以 CSV 形式存放在一系列文件中，每个文件是一个方言点。
    如果指定了方言 ID 和对应的文件，则以该批文件作为数据集，否则从指定的目录查找所有文件作为数据集
    """

    def __init__(
        self,
        dialect_ids: list[str] | None = None,
        files: list[str] | None = None,
        data_dir: str | None = None,
        dialect_file: str | None = None,
        character_file: str | None = None,
        name: str | None = None
    ):
        """
        Parameters:
            dialect_ids: 包含的方言 ID 列表
            files: 每个方言 ID 对应的文件路径
            data_dir: 数据集所在的目录路径
            dialect_file: 方言信息文件路径
            character_file: 字信息文件路径
        """

        if data_dir is not None:
            data_dir = os.path.abspath(data_dir)

        if dialect_file is not None:
            dialect_file = os.path.abspath(dialect_file)
        elif data_dir is not None and \
            os.path.isfile(p := os.path.join(data_dir, '.dialects')):
            # 指定了数据目录且检测到方言信息文件
            dialect_file = p

        if character_file is not None:
            character_file = os.path.abspath(character_file)
        elif data_dir is not None and \
            os.path.isfile(p := os.path.join(data_dir, '.characters')):
            # 指定了数据目录且检测到字信息文件
            character_file = p

        if data_dir is not None:
            if dialect_ids is None:
                # 未指定方言 ID 但指定了数据目录
                # 把目录下每个文件看成一个方言点，主文件名为方言 ID
                file_map = []
                for c, _, fs in os.walk(data_dir):
                    for f in fs:
                        did = os.path.splitext(f)[0]
                        p = os.path.join(c, f)
                        if p != dialect_file and p != character_file:
                            file_map.append((did, p))

                # 按方言 ID 排序
                file_map.sort(key=operator.itemgetter(0))
                dialect_ids, files = zip(*file_map)

            elif files is None:
                # 指定了方言 ID 但未指定文件列表，以方言 ID 为文件名
                files = [os.path.join(data_dir, i) for i in dialect_ids]

        if name is None and data_dir is not None:
            name = os.path.basename(data_dir)

        super().__init__(name=name)
        self._file_map = pandas.Series(files, index=dialect_ids)
        self._dialect_file = dialect_file
        self._character_file = character_file

    def _get_raw_data(self, did: str) -> pandas.DataFrame:
        """
        Load the pronunciation data of a dialect.

        Parameters
        ----------
        did : str
            ID of the dialect to load.

        Returns
        -------
        data : pandas.DataFrame
            Table of the dialect pronunciation data, holding only the
            columns really provided by the data file. Records without a
            valid character ID or any valid feature value are dropped;
            feature columns missing from the file are derived on demand
            from the recorded final or pronunciation columns.
        """

        data = pandas.read_csv(
            self._file_map[did], dtype=str, encoding="utf-8"
        )

        if "cid" in data:
            identity = "cid"
        elif "character" in data:
            identity = "character"
        else:
            raise KeyError("cid")

        features = [name for name in _FEATURE_COLUMNS if name in data]
        if not features:
            raise ValueError(
                f"{did} data must contain any of {', '.join(_FEATURE_COLUMNS)}"
            )

        # drop records without a valid character identity or feature value
        no_value = data[identity].isna() | data[features].isna().all(axis=1)
        if no_value.any():
            logger.warning(
                f"dropped {no_value.sum()} record(s) without character "
                f"identity or any valid feature value of dialect {did}"
            )
            data = data[~no_value]

        return data

    @property
    def dialect_ids(self) -> list[str]:
        return self._file_map.index.tolist()

    @functools.cached_property
    def dialects(self) -> pandas.DataFrame:
        """
        加载方言信息并返回
        """

        if self._dialect_file is None:
            return pandas.DataFrame(index=self._file_map.index)
        else:
            return pandas.read_csv(
                self._dialect_file,
                index_col='did',
                dtype={'did': str}
            ).reindex(self._file_map.index)

    @functools.cached_property
    def characters(self) -> pandas.DataFrame:
        """
        加载字信息并返回
        """

        if self._character_file is None:
            return super().characters
        else:
            characters = pandas.read_csv(self._character_file, dtype=str)
            if "character" not in characters:
                characters["character"] = pandas.NA
            if "cid" not in characters:
                characters["cid"] = characters["character"]
            return characters.set_index("cid")


class BeidazihuiDataset(Dataset):
    """
    Dialect pronunciation data of "Hanyu Fangyan Zihui" (漢語方音字彙).

    The data comes from Beijing Daxue 北京大学 (1962): "Hanyu Fangyan Zihui
    漢語方音字彙" (Chinese dialect character pronunciation list), digitized
    in the lexibank/beidazihui repository, see:
    https://github.com/lexibank/beidazihui. The raw pronunciation data is
    stored as a ``characters.tsv`` table under the ``raw`` directory of
    the repository, with one reading per row.

    The dataset contains 18 modern dialect varieties and one historical
    reconstruction (Zhongyuan Yinyun). Only modern dialect data is used.
    Dialect IDs are the English DOCULECT values in ``characters.tsv``.
    """

    # download URL of the GitHub repository archive
    _URL = (
        "https://github.com/lexibank/beidazihui"
        "/archive/refs/heads/master.zip"
    )

    # whitelist of the 18 modern dialect DOCULECT values
    _DIALECTS = frozenset({
        "Beijing", "Changsha", "Chaozhou", "Chengdu", "Fuzhou",
        "Guangzhou", "Hankou", "Jinan", "Meixian", "Nanchang",
        "Shanghai", "Shuangfeng", "Suzhou", "Taiyuan", "Wenzhou",
        "Xi_an", "Xiamen", "Yangzhou"
    })

    def __init__(
        self,
        cache_dir: str,
        name: str = "beidazihui",
        empty_value: str | None = "∅",
    ):
        """
        Parameters
        ----------
        cache_dir : str
            Path of the directory where cached files are stored.
        name : str, default="beidazihui"
            Name of the dataset.
        empty_value : str or None, default="∅"
            Placeholder for zero segments. Use None or an empty string to
            leave parsed zero segments unmarked.
        """

        super().__init__(
            name=name,
            description=(
                "Hanyu fangyin zihui (漢語方音字彙) dialect "
                "pronunciation data."
            ),
            empty_value=empty_value,
        )
        self._cache_dir = os.path.abspath(cache_dir)

    @functools.cached_property
    def _characters(self) -> pandas.DataFrame:
        """Load the raw ``characters.tsv`` table."""

        path = os.path.join(self._cache_dir, "characters.tsv")
        if not os.path.exists(path):
            download_and_extract(self._cache_dir, self._URL, "raw")

        logger.debug(f"load characters from {path}")
        return pandas.read_csv(
            path,
            sep="\t",
            dtype=str,
            encoding="utf-8"
        )

    def get_dialects(self, refresh: bool = False) -> pandas.DataFrame:
        """
        Load dialect information and generate the cache file.

        Parameters
        ----------
        refresh : bool, default=False
            Whether to force regeneration of the cache file.

        Returns
        -------
        dialects : pandas.DataFrame
            Table of dialect information, indexed by dialect ID, with a
            single ``name`` column equal to the dialect ID.

        Notes
        -----
        Dialect IDs and names are the English DOCULECT values in
        ``characters.tsv``, restricted to a predefined dialect whitelist.
        The historical reconstruction Zhongyuan Yinyun is not included.
        """

        cache_path = os.path.join(self._cache_dir, ".dialects")
        if os.path.isfile(cache_path) and not refresh:
            logger.info(
                f"load dialect information from cache file {cache_path} ."
            )
            dialects = pandas.read_csv(
                cache_path,
                encoding="utf-8",
                dtype={"did": str}
            ).set_index("did")
        else:
            available = self._characters["DOCULECT"].dropna().unique()
            dialect_ids = sorted(set(available) & self._DIALECTS)
            dialects = pandas.DataFrame(
                {"name": dialect_ids},
                index=pandas.Index(dialect_ids, name="did"),
            )

            logger.info(
                f"save dialect information to cache file {cache_path} ."
            )
            dialects.to_csv(cache_path, encoding="utf-8", lineterminator="\n")

        return dialects

    def _get_raw_data(self, did: str) -> pandas.DataFrame:
        """
        Load pronunciation data of a dialect.

        Parameters
        ----------
        did : str
            ID of the dialect to load, i.e. the DOCULECT value in the raw
            data.

        Returns
        -------
        data : pandas.DataFrame
            Table of dialect pronunciation data, with empty initial,
            final, and tone segments replaced by the placeholder.

        Notes
        -----
        If the data file does not exist, it is downloaded from the project
        page first. The raw VALUE is already segmented by dots, and a "/"
        in the tone segment marks alternate tone values of one reading.
        Empty initial, final, and tone segments are replaced by the
        configured zero-segment placeholder when it is non-empty.
        """

        path = os.path.join(self._cache_dir, "characters.tsv")
        if not os.path.exists(path):
            download_and_extract(self._cache_dir, self._URL, "raw")

        logger.debug(f"load data of {did} from {path}")
        data = self._characters[self._characters["DOCULECT"] == did].copy()

        # keep Chinese characters only, filter out non-character entries
        # like "E" used for initial/final charts
        no_value = (
            ~data["CHARACTER"].str.match(r"[\u4e00-\u9fff]", na=False)
            | data["VALUE"].isna()
            | data["VALUE"].eq("")
        )
        if no_value.any():
            logger.warning(
                f"dropped {no_value.sum()} record(s) without a character "
                f"or pronunciation value of dialect {did}"
            )
            data = data[~no_value]

        # the raw VALUE is already segmented by dots or spaces, e.g.
        # "t.i.ŋ.⁵⁵" -> ["t", "i", "ŋ", "⁵⁵"]; the first segment is the
        # initial, an empty first segment marks a zero initial, the middle
        # segments form the final, and the last segment is the tone, which
        # may contain alternate tone values separated by "/", e.g. "⁵³/⁵⁵"
        segments = data["VALUE"].str.split(r"[. ]", regex=True)
        data["tone"] = segments.str[-1]
        data["initial"] = segments.str[0]
        data["final"] = segments.str[1:-1].str.join("")

        # clean the initial and final separately
        data["initial"] = preprocessing.clean_ipa(data["initial"], force=True)
        data["final"] = preprocessing.clean_ipa(data["final"], force=True)

        if self._empty_value:
            data[["initial", "final", "tone"]] = data[
                ["initial", "final", "tone"]
            ].replace("", self._empty_value)

        data = data.rename(columns={"CHARACTER": "character"})

        return data[[
            "character",
            "initial",
            "final",
            "tone"
        ]]

    @property
    def dialect_ids(self) -> list[str]:
        """List of dialect IDs in the dataset."""

        return self.dialects.index.tolist()

    @functools.cached_property
    def dialects(self) -> pandas.DataFrame:
        return self.get_dialects()

    @functools.cached_property
    def characters(self) -> pandas.DataFrame:
        """
        Load character information.

        The cache file is used if it exists, otherwise the information is
        computed from all dialect data.
        """

        try:
            path = os.path.join(self._cache_dir, ".characters")
            logger.debug(f"load character information from {path}")
            return pandas.read_csv(
                path, index_col="cid", dtype=str, encoding="utf-8",
            )

        except FileNotFoundError:
            logger.info(f"{path} not found, get character information from data.")
            characters = super().characters

            logger.debug(f"save character information to {path}")
            characters.to_csv(
                path,
                encoding="utf-8",
                lineterminator="\n"
            )

            return characters


class CCRDataset(Dataset):
    """
    小学堂汉字古今音资料库的现代方言数据集

    见：https://xiaoxue.iis.sinica.edu.tw/ccrdata/。
    """

    def __init__(
        self,
        cache_dir: str,
        name: str = 'CCR',
        dialect_file: str = os.path.join(
            os.path.dirname(__file__),
            'ccr_dialects.csv'
        )
    ):
        """
        Parameters:
            cache_dir: 缓存文件所在目录路径
            name: 数据集名称
            dialect_file: 指定方言信息文件，默认使用随库自带的文件
        """

        super().__init__(
            name=name,
            description=(
                "Modern dialect pronunciation data "
                "from Chinese Character Readings (漢字古今音資料庫)."
            )
        )
        self._cache_dir = os.path.abspath(cache_dir)
        self._dialect_file = os.path.abspath(dialect_file)

        # 加载方言信息
        info = pandas.read_csv(
            os.path.join(os.path.dirname(__file__), 'ccr_dialects.csv'),
            dtype=str
        ).dropna(subset=['編號'])

        # 各方言数据下载地址及下载后解压的文件路径
        self._file_map = pandas.DataFrame(
            {
                'url': 'https://xiaoxue.iis.sinica.edu.tw/ccrdata/file/' \
                    + info['方言'].map({
                    '官話': 'ccr04_guanhua_data_xlsx.zip',
                    '晉語': 'ccr05_jinyu_data_xlsx.zip',
                    '吳語': 'ccr06_wuyu_data_xlsx.zip',
                    '徽語': 'ccr07_huiyu_data_xlsx.zip',
                    '贛語': 'ccr08_ganyu_data_xlsx.zip',
                    '湘語': 'ccr09_xiangyu_data_xlsx.zip',
                    '閩語': 'ccr10_minyu_data_xlsx.zip',
                    '粵語': 'ccr11_yueyu_data_xlsx.zip',
                    '平話': 'ccr12_pinghua_data_xlsx.zip',
                    '客語': 'ccr13_keyu_data_xlsx.zip',
                    '其他土話': 'ccr14_otherdialects_data_xlsx.zip'
                }).values,
                'file': (self._cache_dir + os.sep + info['編號'] + ' ' \
                    + info['方言'].where(info['方言'] != '官話', info['區']) + \
                    '_' + info['方言點'] + '.xlsx').values
            },
            index = info['編號'].rename('did')
        )

    @classmethod
    def clean_subgroup(cls, subgroup: pandas.Series) -> pandas.Series:
        """
        清洗方言子分区信息

        只有官话、闽语、平话、土话有子分区。

        Parameters:
            subgroup: 原始方言子分区信息列表

        Returns:
            output: 清洗后的方言子分区列表
        """

        return pandas.Series(numpy.where(
            subgroup.str.contains('北京|東北|冀鲁|胶遼|中原|蘭銀|江淮|西南', na=False),
            subgroup.str.replace(
                '.*(北京|東北|冀鲁|胶遼|中原|蘭銀|江淮|西南).*',
                r'\1官話',
                regex=True
            ),
            numpy.where(
                subgroup.str.contains('閩東|閩南|閩北|閩中|莆仙|邵將|瓊文', na=False),
                subgroup.str.replace(
                    '.*(閩東|閩南|閩北|閩中|莆仙|邵將|瓊文).*',
                    r'\1區',
                    regex=True
                ),
                numpy.where(
                    subgroup.str.contains('^桂南|桂北', na=False),
                    subgroup.str.replace('^(桂南|桂北).*', r'\1平話', regex=True),
                    numpy.where(
                        subgroup.str.contains('湘南|粵北', na=False),
                        subgroup.str.replace('.*(湘南|粵北).*', r'\1土話', regex=True),
                        ''
                    )
                )
            )
        ), index=subgroup.index).replace('', pandas.NA)

    @staticmethod
    @retry.retry(exceptions=urllib.error.URLError, tries=3, delay=1)
    def download(url: str, output: str) -> None:
        """
        从小学堂网站下载方言读音数据

        Parameters:
            url: 下载地址
            output: 保存下载解压文件的本地目录
        """

        logger.info(f'downloading {url} ...')

        # 设置 User-Agent，否则请求会被拒绝
        req = urllib.request.Request(
            url,
            headers={'User-Agent': 'Mozilla/5.0'}
        )
        with urllib.request.urlopen(req) as res:
            with zipfile.ZipFile(io.BytesIO(res.read())) as zf:
                logger.info(f'extracting files to {output} ...')
                os.makedirs(output, exist_ok=True)

                for info in zf.infolist():
                    # 压缩包路径编码为 Big5，但 zipfile 默认用 CP437 解码，需重新用 Big5 解码
                    try:
                        fname = info.filename.encode('cp437').decode('big5')
                    except UnicodeError:
                        fname = info.filename
                    # 改正文件名中的别字
                    fname = fname.replace('閔', '閩')

                    logger.info(f'extracting {fname} ...')
                    with open(os.path.join(output, fname), 'wb') as of:
                        of.write(zf.read(info))

        logger.info('done.')

    def _get_raw_data(self, did: str) -> pandas.DataFrame:
        """
        加载方言字音数据

        Parameters:
            did: 要加载的方言 ID

        Returns:
            data: 方言读音数据表

        如果要加载的数据文件不存在，先从网站下载。
        """

        info = self._file_map.loc[did]
        if not os.path.isfile(info['file']):
            # 方言数据文件不存在，从网站下载
            self.download(info['url'], self._cache_dir)

        logger.info(f'loading data from {info["file"]} ...')
        data = pandas.read_excel(info['file'], dtype=str)

        # 替换列名为统一的名称
        data.rename(columns={
            '字號': 'cid',
            '字': 'character',
            '聲母': 'initial',
            '韻母': 'final',
            '調值': 'tone',
            '調類': 'tone_category',
            '備註': 'note',
            'Order': 'cid',
            'Char': 'character',
            'ShengMu': 'initial',
            'YunMu': 'final',
            'DiaoZhi': 'tone',
            'DiaoLei': 'tone_category',
            'Comment': 'note'
        }, inplace=True)

        # 多音字每个读音为一行，但有些多音字声韵调部分相同的，只有其中一行标了数据，
        # 其他行为空。对于这些空缺，使用同字第一个非空的的读音填充
        data.fillna(
            data.groupby('cid')[['initial', 'final', 'tone', 'tone_category']].transform('first'),
            inplace=True
        )

        # 清洗数据集特有的错误
        if id == '118':
            data['final'] = data['final'].str.translate({
                0x003f: 0x028f, # QUESTION MARK -> LATIN LETTER SMALL CAPITAL Y
            })
        elif id == '178':
            data['initial'] = data['initial'].str.translate({
                0x0237: 0x0255, # LATIN SMALL LETTER DOTLESS J -> LATIN SMALL LETTER C WITH CURL
            })

        # 清洗读音数据。一个格子可能记录了多个音，用点分隔，只取第一个
        data['initial'] = preprocessing.clean_initial(
            preprocessing.clean_ipa(data['initial'].str.split('.').str[0])
        )
        data['final'] = preprocessing.clean_final(
            preprocessing.clean_ipa(data['final'].str.split('.').str[0])
        )
        data['tone'] = preprocessing.clean_tone(
            data['tone'].str.split('.').str[0].str.translate({
                0x0030: 0x2205, # DIGIT ZERO -> EMPTY SET
            })
        )
        data['tone_category'] = data['tone_category'].str.split('.').str[0] \
            .str.replace(r'[^上中下變陰陽平去入輕聲]', '', regex=True)

        data.replace('', pandas.NA, inplace=True)

        # drop records without a character ID or any valid feature value
        no_value = (
            data["cid"].isna()
            | data[["initial", "final", "tone"]].isna().all(axis=1)
        )
        if no_value.any():
            logger.warning(
                f"dropped {no_value.sum()} record(s) without character ID "
                f"or any valid feature value of dialect {did}"
            )
            data = data[~no_value]

        data['did'] = did
        return data[[
            "did",
            "cid",
            "character",
            "initial",
            "final",
            "tone",
            "tone_category",
            "note"
        ]]

    @property
    def dialect_ids(self) -> list[str]:
        return self.dialects.index.tolist()

    @functools.cached_property
    def dialects(self) -> pandas.DataFrame:
        """
        加载方言点信息并返回
        """

        dialects = pandas.read_csv( self._dialect_file, dtype={'編號': str}) \
            .rename(columns={
                '方言': 'group',
                '區': 'subgroup',
                '片／小區': 'cluster',
                '小片': 'subcluster',
                '方言點': 'name',
                '緯度': 'latitude',
                '經度': 'longitude',
                '編號': 'did'
            }) \
            .dropna(subset=['did']).set_index('did')

        # 少数方言名称转成更通行的名称；部分方言点包含来源文献，删除
        dialects = dialects.replace({'group': {'客語': '客家話', '其他土話': '土話'}}) \
            .assign(subgroup=self.clean_subgroup(dialects['subgroup'])) \
            .assign(spot=dialects['name'].str.replace(
                r'\(安徽省志\)|\(珠江三角洲\)|\(客贛方言調查報告\)|\(廣西漢語方言\)'
                r'|\(平話音韻研究\)|\(廣東閩方言\)|\(漢語方音字匯\)|\(當代吳語\)',
                '',
                regex=True
            ))

        # 把方言信息转换成简体中文
        dialects.update(
            dialects[['group', 'subgroup', 'cluster', 'subcluster', 'spot']] \
                .map(opencc.OpenCC('t2s').convert, na_action='ignore')
        )

        return dialects.reindex([
            'name',
            'province',
            'city',
            'county',
            'town',
            'village',
            'group',
            'subgroup',
            'cluster',
            'subcluster',
            'spot',
            'latitude',
            'longitude'
        ], axis=1)

    @functools.cached_property
    def characters(self) -> pandas.DataFrame:
        """
        加载字信息

        优先从缓存文件加载，如果文件不存在，会根据全部方言数据统计，这样会触发下载全部方言
        """

        try:
            # 尝试从缓存文件加载字信息
            path = os.path.join(self._cache_dir, '.characters')
            logger.debug(f'load character information from {path}')
            return pandas.read_csv(
                path,
                dtype=str,
                encoding='utf-8'
            ).set_index('cid')

        except FileNotFoundError:
            # 缓存文件不存在，从方言读音数据统计字信息
            logger.info(f'{path} not found, get dialect information from data.')
            characters = super().characters

            # 保存到缓存文件
            logger.debug(f'save dialect information to {path}')
            characters.to_csv(path, encoding='utf-8', lineterminator='\n')

            return characters


class MCPDictDataset(Dataset):
    """
    汉字音典方言数据集

    见：https://mcpdict.sourceforge.io/。
    """

    # 项目数据下载地址
    _URL = 'https://github.com/osfans/MCPDict/archive/refs/heads/master.zip'

    def __init__(
        self,
        cache_dir: str,
        name: str = "MCPDict",
        empty_value: str | None = "∅",
    ):
        """Initialize an MCPDict dataset.

        Parameters
        ----------
        cache_dir : str
            Directory containing cached source files.
        name : str, default="MCPDict"
            Dataset name.
        empty_value : str or None, default="∅"
            Placeholder for zero segments. Use None or an empty string to
            leave parsed zero segments unmarked.
        """

        super().__init__(
            name=name,
            description="MCPDict (漢字音典) dialect pronunciation data.",
            empty_value=empty_value,
        )
        self._cache_dir = os.path.abspath(cache_dir)

    @functools.cached_property
    def tone_map(self) -> pandas.DataFrame:
        """
        从方言详情提取声调调值和调类的映射表

        Returns:
            tone_map: 方言 ID 到声调映射表的映射表，索引为方言 ID 和调号数字，
                包含 tone 和 tone_category 两列

        如果文件不存在，先从项目页面下载。
        """

        fname = os.path.join(self._cache_dir, '_詳情.json')
        if not os.path.exists(fname):
            # 数据文件不存在，先从汉字音典项目页面下载
            download_and_extract(
                self._cache_dir, self._URL, ["tools", "tables", "output"]
            )

        info = pandas.read_json(fname, orient='index', encoding='utf-8')

        tm = []
        for t in info['聲調'].map(json.loads):
            tm.append(
                pandas.DataFrame(t, index=['tone', '', '', 'tone_category', '']) \
                    .T[['tone', 'tone_category']]
            )

        tm = pandas.concat(tm, axis=0, keys=info.index)
        # 少数连读声调有特殊符号，暂时去除
        tm['tone'] = tm['tone'].str.replace(
            f'[^{"".join(preprocessing._TONES)}]',
            '',
            regex=True
        )

        return tm

    def get_dialects(self, refresh: bool = False) -> pandas.DataFrame:
        """
        加载方言点信息并生成缓存文件

        Parameters:
            refresh: 强制重新生成缓存文件

        Returns:
            dialects: 方言点信息数据表

        如果存在缓存文件且 `refresh` 为 False，从缓存文件读取方言点信息。
        否则根据原始文件生成方言点信息，如果原始文件不存在，先从项目页面下载。
        """

        cache_path = os.path.join(self._cache_dir, '.dialects')
        if os.path.isfile(cache_path) and not refresh:
            # 缓存文件已存在且不强制刷新，从缓存文件读取方言信息
            logger.info(f'load dialect information from cache file {cache_path} .')
            dialects = pandas.read_csv(cache_path, encoding='utf-8', dtype={'did': str}) \
                .set_index('did')

        else:
            fname = os.path.join(self._cache_dir, '_詳情.json')
            if not os.path.exists(fname):
                # 数据文件不存在，先从汉字音典项目页面下载
                download_and_extract(
                    self._cache_dir, self._URL, ["tools", "tables", "output"]
                )

            logger.debug(f'load dialect information from {fname}')
            dialects = pandas.read_json(fname, orient='index', encoding='utf-8')

            # 汉典的方言数据实际来自小学堂，已收录在小学堂数据集，此处剔除
            # 汉字音典数据包含历史拟音、域外方音等，只取用现代方言数据，且必须有声调数据
            dialects = dialects[
                (~dialects['地圖集二分區'].isin(['歷史音', '民族語', '域外方音', '戲劇'])) \
                & ((self.tone_map.groupby(level=0)['tone'].nunique() > 1) \
                    .reindex(dialects.index, fill_value=False)) \
                & ((self._cache_dir + os.sep + dialects.index + '.tsv') \
                    .map(os.path.isfile))
            ]

            # 部分方言数据不适合批量处理，根据读音数据进一步过滤
            keep = numpy.zeros(dialects.shape[0], dtype=bool)
            for i, did in enumerate(dialects.index):
                fname = os.path.join(self._cache_dir, did + '.tsv')
                logger.debug(f'load dialect data from {fname}')
                data = pandas.read_csv(
                    fname,
                    sep='\t',
                    usecols=[1],
                    dtype=str,
                    quoting=csv.QUOTE_NONE,
                    encoding='utf-8',
                    on_bad_lines='warn'
                )
                segments = data.iloc[:, 0].str.extract(
                    r'([^0-9]*)([0-9][0-9a-z]*)?',
                    expand=False
                )

                # 只保留有声调的方言
                if segments.iloc[:, 1].isna().all():
                    logger.warning(f'skip {did} with no tone')

                # 只取用国际音标注音的数据，使用分类器根据读音字符串判断
                elif (rt := preprocessing.get_romanization_type(
                    ''.join(segments.iloc[:, 0].dropna())
                )) != 'IPA':
                    logger.warning(f'skip {did} with romanization type {rt}')

                else:
                    keep[i] = True

            dialects = dialects[keep]

            # 解析方言分类
            cat = dialects['地圖集二分區'].str.split('－')
            # 乡话使用了异体字，OpenCC 无法转成简体，特殊处理
            dialects = dialects.assign(
                group=cat.str[0].replace('鄕話', '鄉話'),
                cluster=cat.str[1],
                subcluster=cat.str[2]
            )

            mask = dialects['group'].str.endswith('官話') \
                | dialects['group'].str.endswith('官话')
            dialects.loc[mask, 'subgroup'] = dialects.loc[mask, 'group']
            dialects.loc[mask, 'group'] = '官話'

            # 原始分区不分平话和土话，根据子分区信息尽量分开
            mask = dialects['group'] == '平話和土話'
            dialects.loc[mask, 'group'] = numpy.where(
                dialects.loc[mask, 'cluster'].isin(['桂南片', '桂北片']),
                '平話',
                '土話'
            )

            # 解析经纬度
            dialects[['latitude', 'longitude']] = dialects['經緯度'].str.partition(',') \
                .iloc[:, [2, 0]].astype(float, errors='ignore')

            dialects = dialects.rename_axis('did').rename(columns={
                '語言': 'name',
                '簡稱': 'spot',
                '省': 'province',
                '市': 'city',
                '縣': 'county',
                '鎮': 'town',
                '村': 'village',
            })

            # 把方言信息转换成简体中文
            dialects.update(dialects[[
                'province',
                'city',
                'county',
                'town',
                'village',
                'group',
                'subgroup',
                'cluster',
                'subcluster',
                'spot'
            ]].map(opencc.OpenCC('t2s').convert, na_action='ignore'))

            dialects = dialects.reindex([
                'name',
                'province',
                'city',
                'county',
                'town',
                'village',
                'group',
                'subgroup',
                'cluster',
                'subcluster',
                'spot',
                'latitude',
                'longitude'
            ], axis=1)

            # 保存到缓存文件
            logger.info(f'save dialect information to cache file {cache_path} .')
            dialects.to_csv(cache_path, encoding='utf-8', lineterminator='\n')

        return dialects

    def _get_raw_data(self, did: str) -> pandas.DataFrame:
        """
        加载方言读音数据

        Parameters:
            did: 要加载的方言 ID

        Returns:
            data: 方言读音数据表

        如果文件不存在，先从项目页面下载。
        """

        fname = os.path.join(self._cache_dir, did + '.tsv')
        if not os.path.exists(fname):
            # 数据文件不存在，先从汉字音典项目页面下载
            download_and_extract(
                self._cache_dir, self._URL, ["tools", "tables", "output"]
            )

        logger.debug(f'load data from {fname}')
        data = pandas.read_csv(
            fname,
            sep='\t',
            header=None,
            names=['character', 'ipa', 'note'],
            dtype=str,
            na_values={'character': '\u25a1'},   # 方框代表有音无字
            quoting=csv.QUOTE_NONE,
            comment='#',
            encoding='utf-8',
            on_bad_lines='warn'
        )

        data['ipa'] = data['ipa'].str.translate({
            0x008f: 0x027f, # -> LATIN SMALL LETTER REVERSED R WITH FISHHOOK
            0x0090: 0x0285, # -> LATIN SMALL LETTER SQUAT REVERSED ESH
        })
        data.replace('', pandas.NA, inplace=True)

        # the raw readings are split into the syllable and the trailing
        # digits, which are tone categories rather than tone values
        seg = data.pop('ipa').str.extract(r'([^0-9]*)([0-9][0-9a-z]*)?')
        syllable = preprocessing.clean_ipa(seg.iloc[:, 0], force=True)

        # the raw readings of the MCPDict annotate tone categories, which
        # are mapped to tone values and categories by the dialect info;
        # the tone value mapped from the category is kept as a raw
        # column, and so is the pronunciation column composed of the
        # syllable and the mapped tone value, from which the initial,
        # medial, nucleus and coda columns are derived on demand
        mapped = self.tone_map.loc[did].reindex(seg.iloc[:, 1])
        data['tone'] = mapped['tone'].values
        data['tone_category'] = mapped['tone_category'].values
        data["pronunciation"] = syllable.fillna("") \
            + data["tone"].fillna("")
        data["pronunciation"] = data["pronunciation"].replace(
            "", pandas.NA
        )

        # drop records without a character identity or pronunciation
        no_value = data["character"].isna() | data["pronunciation"].isna()
        if no_value.any():
            logger.warning(
                f"dropped {no_value.sum()} record(s) without a character "
                f"or pronunciation of dialect {did}"
            )
            data = data[~no_value]

        return data[[
            "character",
            "pronunciation",
            "tone",
            "tone_category",
            "note"
        ]]

    @property
    def dialect_ids(self) -> list[str]:
        return self.dialects.index.tolist()

    @functools.cached_property
    def dialects(self) -> pandas.DataFrame:
        return self.get_dialects()

    @functools.cached_property
    def characters(self) -> pandas.DataFrame:
        """
        加载字信息

        优先从缓存文件加载，如果文件不存在，会根据全部方言数据统计，这样会触发下载全部方言
        """

        try:
            # 尝试从缓存文件加载字信息
            path = os.path.join(self._cache_dir, '.characters')
            logger.debug(f'load character information from {path}')
            return pandas.read_csv(
                path,
                index_col="cid",
                dtype=str,
                encoding="utf-8",
            )

        except FileNotFoundError:
            # 缓存文件不存在，从方言读音数据统计字信息
            logger.info(f'{path} not found, get dialect information from data.')
            characters = super().characters

            # 保存到缓存文件
            logger.debug(f'save dialect information to {path}')
            characters.to_csv(
                path,
                encoding="utf-8",
                lineterminator="\n"
            )

            return characters


class ZhongguoyuyanDownloader:
    """
    用于从中国语言资源保护工程采录展示平台网站下载方言数据的工具类
    """

    def __init__(
        self,
        url: str = 'https://zhongguoyuyan.cn',
        timeout: float = 300,
        delay: float = 10
    ):
        """
        Parameters:
            url: 中国语言资源保护工程采录展示平台的网址
            timeout: 请求网页的超时时间
            delay: 请求之间间隔的秒数，为减轻网站压力，早于间隔时间的请求会等够间隔时间才真正请求
        """

        self._url = url
        self._timeout = timeout
        self._delay = delay
        self._lock = threading.Lock()
        self._last_get_time = None
        self._get_count = 0

    def __del__(self) -> None:
        # 关闭浏览器
        logger.info('close browser.')
        try:
            self._driver.quit()
        except (
            AttributeError,
            selenium.common.exceptions.InvalidSessionIdException
        ):
            ...

    def get(
        self,
        path: str,
        selector: str | None = None,
        data_path: str | None = None
    ) -> str:
        """
        使用外部浏览器从网站下载指定的数据

        Parameters:
            path: 数据对应的网页路径
            selector: 使用 CSS 选择器指定元素，等待该元素就绪再取数据
            data_path: 实际数据资源的路径，用于提取数据，为空时和 `path` 相同

        通过调用浏览器请求数据所在的页面实现，如该页面要求登录访问，需在浏览器界面手工登录，
        然后自动跳转到请求的页面
        """

        url = self._url + path
        data_url = url if data_path is None else self._url + data_path

        # 同一时间只允许一个线程操作浏览器
        with self._lock:
            if self._delay is not None and self._last_get_time is not None:
                intv = time.time() - self._last_get_time
                if intv < self._delay:
                    # 请求间隔时间过短，等够间隔时间
                    left = self._delay - intv
                    logger.info(
                        f'{intv:.0f}s < {self._delay:.0f}s since last request, '
                        f'please wait another {left:.0f}s.'
                    )
                    time.sleep(left)

            try:
                self._driver.title
            except (
                AttributeError,
                selenium.common.exceptions.InvalidSessionIdException
            ):
                # 未打开浏览器，或会话已过期，重新打开浏览器，开启日志以便跟踪请求到的数据
                options = selenium.webdriver.chrome.options.Options()
                options.set_capability('goog:loggingPrefs', {'performance': 'ALL'})
                logger.info(f'open Chrome with options = {options} .')
                self._driver = selenium.webdriver.Chrome(options=options)
                # 设置等待超时时间
                self._driver.implicitly_wait(self._timeout)

            # 调用浏览器请求指定数据，如需登录，需在浏览器界面手工登录，然后会自动跳转到请求的页面
            logger.debug(f'get {url}')
            self._last_get_time = time.time()
            self._driver.get(url)
            self._get_count += 1
            if self._get_count % 100 == 0:
                logger.warning(
                    f'{self._get_count} requests reached, '
                    'consider pause or your account may be BANNED!'
                )

            # 等待指定的网页元素加载完毕
            if selector is not None:
                logger.debug(f'wait for element {selector}')
                self._driver.find_element(
                    selenium.webdriver.common.by.By.CSS_SELECTOR,
                    selector
                )

            # 从浏览器网络日志查找后台真正的数据资源信息
            logger.debug(f'search for response of {data_url}')
            request_id = None
            for log in self._driver.get_log('performance'):
                try:
                    message = json.loads(log['message'])['message']
                    if message['method'] == 'Network.responseReceived' \
                        and message['params']['response']['url'] == data_url:
                            request_id = message['params']['requestId']
                            logger.debug(f'found {data_url}, requestId = {request_id}')

                except (KeyError, TypeError) as e:
                    logger.warning(e)

            if request_id is None:
                raise RuntimeError(f'no response received for {data_url} !')
            else:
                # 调用浏览器获取响应数据
                rsp = self._driver.execute_cdp_cmd(
                    'Network.getResponseBody',
                    {'requestId': request_id}
                )
                return rsp.get('body')

    def get_survey(self) -> str:
        """
        获取调查的所有方言点信息

        Returns:
            data: 从网站下载的方言点信息原始数据
        """

        return self.get(
            '/index',
            'span.number___n9qo2',
            '/api/mongo/query/latestSurveyMongo'
        )

    def get_standard(self) -> str:
        """
        获取方言调查标准，包括字、词、句的列表

        Returns:
            data: 从网站下载的方言调查标准原始数据
        """

        return self.get('/api/api/media/standard')

    def get_point(self, id: str) -> str:
        """
        获取指定的方言点数据

        Parameters:
            id: 方言 ID

        Returns:
            data: 从网站下载的方言点原始数据
        """

        return self.get(
            '/point/' + id,
            '[data-row-key="0001"]',
            '/api/mongo/resource/normal'
        )


class DummyZhongguoyuyanDownloader:
    """
    未安装 selenium 时占位用的假类
    """

    def __init__(self, *args, **kwargs):
        ...

    def _noimp(self, *args, **kwargs):
        raise NotImplementedError('selenium not installed.')

    get_survey = _noimp
    get_standard = _noimp
    get_point = _noimp


class ZhongguoyuyanDataset(Dataset):
    """
    中国语言资源保护工程采录展示平台的方言数据集

    见：https://zhongguoyuyan.cn/。
    """

    def __init__(
        self,
        cache_dir: str,
        name: str = 'zhongguoyuyan',
        downloader_kwargs: dict = {}
    ):
        """
        Parameters:
            cache_dir: 缓存文件所在目录路径
            name: 数据集名称
            downloader_kwargs: 传给下载器的参数
        """

        super().__init__(
            name=name,
            description=(
                "Character pronunciation data from "
                "China's language resources protection project (中国语言资源保护工程)."
            )
        )
        self._cache_dir = cache_dir

        if 'selenium' in globals():
            self._downloader = ZhongguoyuyanDownloader(**downloader_kwargs)
        else:
            logger.warning(
                f'Cannot download {name} automatically without selenium, '
                'make sure you have downloaded it manually '
                f'from https://zhongguoyuyan.cn/ to {cache_dir} .'
            )
            self._downloader = DummyZhongguoyuyanDownloader(**downloader_kwargs)

    def load_or_download(self, name: str):
        """
        从本地缓存文件加载数据，如不存在本地缓存文件，先从网站下载
        """

        path = os.path.join(self._cache_dir, name + '.json')
        try:
            with open(path, encoding='utf-8') as f:
                # 存在本地缓存文件，从本地加载
                logger.debug(f'load cache file {path}')
                return json.load(f)

        except FileNotFoundError:
            # 不存在本地缓存文件，从网站下载
            logger.info(f'cache file {path} not existing, download from the Web.')
            if name == 'survey':
                # 所有调查的方言点信息
                raw = self._downloader.get_survey()
                data = json.loads(raw)

            elif name == 'standard':
                # 方言调查标准
                raw = self._downloader.get_standard()
                data = json.loads(raw)

            else:
                # 某个方言点的数据
                raw = self._downloader.get_point(name)
                data = json.loads(raw)
                if data['code'] != 200:
                    # 获取方言点数据失败，不写缓存
                    raise RuntimeError(data['description'])

            # 保存缓存文件
            logger.debug(f'save cache file {path}')
            os.makedirs(self._cache_dir, exist_ok=True)
            with open(path, 'w', encoding='utf-8') as f:
                f.write(raw)

            return data

    @staticmethod
    def clean_location(raw: pandas.Series) -> pandas.Series:
        return raw.str.strip() \
            .str.replace('(.)（.*）$', r'\1', regex=True) \
            .str.replace('[（）]', '', regex=True) \
            .str.replace(
                '(?:(?:土家|布依|蒙古|朝鲜|哈尼|.)族|蒙古|哈萨克|苗蔟|少数民族)*自治[州县]+$',
                '',
                regex=True
            ) \
            .str.replace('新疆生产建设兵团.+师', '', regex=True) \
            .str.replace('^(?:.*市区.*|市[内辖].+区)$', '市区', regex=True) \
            .str.replace('^(.{2,})(?:地|新|特|林|综合实验)区$', r'\1', regex=True) \
            .str.replace('(.)县城$', r'\1', regex=True) \
            .str.replace('^(.{2,6})[市州盟县区旗]$', r'\1', regex=True)

    @classmethod
    def get_group(cls, location: pandas.DataFrame) -> pandas.Series:
        """
        从方言点信息中提取所属方言区

        Parameters:
            location: 原始方言点信息数据表

        Returns:
            group: 方言点对应的方言区列表
        """

        def try_get_group(tag: pandas.Series) -> pandas.Series:
            """清洗原始的方言区标记"""

            return pandas.Series(numpy.where(
                tag.str.contains('客', na=False, regex=False),
                '客家话',
                numpy.where(
                    tag.str.contains('[官平土]', na=False),
                    tag.str.replace('.*([官平土]).*', r'\1话', regex=True),
                    numpy.where(
                        tag.str.contains('[吴闽赣粤湘晋徽]', na=False),
                        tag.str.replace('.*([吴闽赣粤湘晋徽]).*', r'\1语', regex=True),
                        ''
                    )
                )
            ), tag.index)

        # 有些方言区，主要是官话的大区被标在不同的字段，尽力尝试获取
        group = try_get_group(location['area'])
        group.where(group != '', try_get_group(location['slice']), inplace=True)

        # 对平话和土话的标注不一致，尽量和下面的子分区对齐
        group[
            (group == '土话') \
            & location['slice'].str.contains('桂南|桂北', na=False, regex=True)
        ] = '平话'

        return group.replace('', pandas.NA)

    @classmethod
    def get_subgroup(self, location: pandas.DataFrame) -> pandas.Series:
        """
        从方言点信息中提取所属子分区

        只有官话、闽语、平话、土话有子分区。

        Parameters:
            location: 原始方言点信息数据表

        Returns:
            subgroup: 方言点对应的方言子分区列表
        """

        def try_get_subgroup(tag: pandas.Series) -> pandas.Series:
            """尝试从标记字符串中匹配方言子分区"""

            return pandas.Series(numpy.where(
                tag.str.contains('北京|东北|冀鲁|胶辽|中原|兰银|江淮|西南', na=False),
                tag.str.replace(
                    '.*(北京|东北|冀鲁|胶辽|中原|兰银|江淮|西南).*',
                    r'\1官话',
                    regex=True
                ),
                numpy.where(
                    tag.str.contains('闽东|闽南|闽北|闽中|莆仙|邵将|琼文', na=False),
                    tag.str.replace(
                        '.*(闽东|闽南|闽北|闽中|莆仙|邵将|琼文).*',
                        r'\1区',
                        regex=True
                    ),
                    numpy.where(
                        tag.str.contains('雷琼|琼雷', na=False),
                        '琼文区',
                        numpy.where(
                            tag.str.contains('桂南|桂北', na=False),
                            tag.str.replace('.*(桂南|桂北).*', r'\1平话', regex=True),
                            numpy.where(
                                tag.str.contains('湘南|粤北', na=False),
                                tag.str.replace(
                                    '.*(湘南|粤北).*',
                                    r'\1土话',
                                    regex=True
                                ),
                                numpy.where(
                                    tag.str.contains('韶州|邵州', na=False),
                                    '粤北土话',
                                    ''
                                )
                            )
                        )
                    )
                )
            ), tag.index)

        subgroup = try_get_subgroup(location['slice'])
        subgroup.where(
            subgroup != '',
            try_get_subgroup(location['area']),
            inplace=True
        )

        return subgroup.replace('', pandas.NA)

    @classmethod
    def get_cluster(self, location: pandas.DataFrame) -> pandas.Series:
        """
        从方言点信息中提取所属方言片

        Parameters:
            location: 方言信息数据表

        Returns:
            cluster: 方言片列表
        """

        def try_get_cluster(tag: pandas.Series) -> pandas.Series:
            """尝试从标记字符串中匹配方言片"""

            return tag[tag.str.match('^.+[^小]片.*$') == True].str.replace(
                '^(?:.*[语话]区?)?([^语话片]*[^小片]片).*$',
                r'\1',
                regex=True
            ).reindex(tag.index)

        cluster = try_get_cluster(location['slice'])
        cluster.where(
            cluster.notna(),
            try_get_cluster(location['slices']),
            inplace=True
        )
        cluster.where(
            cluster.notna(),
            try_get_cluster(location['area']),
            inplace=True
        )

        slice = location.loc[
            location['slice'].str.contains('[不未]明|[语话片]$', regex=True) == False,
            'slice'
        ]
        cluster.where(
            cluster.notna(),
            slice.where(slice.str.len() != 2, slice + '片'),
            inplace=True
        )

        return cluster

    @classmethod
    def get_subcluster(self, location: pandas.DataFrame) -> pandas.Series:
        """
        从方言点信息中提取所属方言小片

        Parameters:
            location: 方言信息数据表

        Returns:
            subcluster: 方言小片列表
        """

        def try_get_subcluster(tag: pandas.Series) -> pandas.Series:
            """尝试从标记字符串中匹配方言小片"""

            return tag[tag.str.match('^.+小片.*$') == True].str.replace(
                '^(?:.*[语话]区?)?(?:[^语话片]*[^小片]片)?([^语话片]+小片).*$',
                r'\1',
                regex=True
            ).reindex(tag.index)

        subcluster = try_get_subcluster(location['slices'])
        subcluster.where(
            subcluster.notna(),
            try_get_subcluster(location['slice']),
            inplace=True
        )
        subcluster.where(
            subcluster.notna(),
            location.loc[
                location['slices'].str.contains(
                    '[不未]明|[语话片]$',
                    regex=True
                ) == False,
                'slices'
            ],
            inplace=True
        )

        return subcluster

    def get_dialects(self, refresh: bool = False) -> pandas.DataFrame:
        """
        从每个方言文件读取方言信息

        Parameters:
            refresh: 强制重新生成缓存文件

        Returns:
            dialects: 方言点信息数据表

        从已下载的文件读取方言信息，不下载新文件。并生成缓存文件。当下载了新方言文件后，
        需强制刷新才能得到新下载方言的信息。
        """

        path = os.path.join(self._cache_dir, '.dialects')
        if os.path.isfile(path) and not refresh:
            # 缓存文件已存在且不强制刷新，从缓存文件读取方言信息
            logger.info(f'load dialect information from cache file {path} .')
            dialects = pandas.read_csv(path, encoding='utf-8', dtype={'did': str}) \
                .set_index('did')

        else:
            # 缓存文件不存在或强制刷新，从每个方言文件读取
            dialects = []
            for did in self.dialect_ids:
                fname = os.path.join(self._cache_dir, did + '.json')
                try:
                    with open(fname, encoding='utf-8') as f:
                        data = json.load(f)
                        loc = data['data']['mapLocation']
                        dialects.append({**loc['location'], **loc['point']})

                except FileNotFoundError:
                    logger.debug(
                        f'{path} not found, dialect information absent for {did}'
                    )

            if len(dialects) == 0:
                # 未下载任何方言文件，方言信息为空
                dialects = pandas.DataFrame()

            else:
                dialects = pandas.DataFrame(dialects) \
                    .rename(columns={'firstLevelid': 'did', 'country': 'county'}) \
                    .set_index('did') \
                    .replace(['', '(无)', '(无）', '无', '（无)', '（无）'], pandas.NA)

                # 从文件名提取方言名称
                dialects['name'] = dialects['filepath'].str.extract(r'/([^#]+)#?需交文件电子版')

                # 以县区名为方言点名称，如县区名为空，依次上溯市名、省级行政区名
                dialects['spot'] = dialects['county'].where(
                    dialects['county'].notna(),
                    dialects['city'].where(dialects['city'].notna(), dialects['province'])
                )

                # 清洗方言区、片、小片名称
                dialects['group'] = self.get_group(dialects)
                dialects['subgroup'] = self.get_subgroup(dialects)
                dialects['cluster'] = self.get_cluster(dialects)
                dialects['subcluster'] = self.get_subcluster(dialects)

                # 个别官话方言点标注的大区和子区不一致，去除
                dialects.loc[
                    (dialects['group'] == '官话') \
                        & ~dialects['subgroup'].str.endswith('官话', na=False),
                    ['group', 'subgroup']
                ] = pandas.NA

                # 个别方言点的经纬度有误，去除
                dialects.loc[~dialects['latitude'].between(0, 55), 'latitude'] = numpy.nan
                dialects.loc[~dialects['longitude'].between(70, 140), 'longitude'] = numpy.nan

            dialect_ids = self.dialect_ids
            if dialects.shape[0] < len(dialect_ids):
                logger.warning(
                    f'generate cache for only {dialects.shape[0]}/{len(dialect_ids)} '
                    'dialect(s), after you download new dialect files, '
                    'call get_dialects(refresh=True) to refresh cache.'
                )

            dialects = dialects.reindex([
                'name',
                'province',
                'city',
                'county',
                'town',
                'village',
                'group',
                'subgroup',
                'cluster',
                'subcluster',
                'spot',
                'latitude',
                'longitude'
            ], axis=1).reindex(dialect_ids)

            # 保存到缓存文件
            logger.info(f'save dialect information to cache file {path} .')
            dialects.to_csv(path, encoding='utf-8', lineterminator='\n')

        return dialects

    def _get_raw_data(self, did: str) -> pandas.DataFrame:
        """
        加载方言字音数据

        Parameters:
            did: 要加载的方言 ID

        Returns:
            data: 方言字音表

        语保数据文件包含了单字、词汇和语法，其中单字包含了老年男性和青年男性两个发音人的数据，
        当前只取其中单字的老年男性数据。如果文件不存在，先从网站下载。
        """

        point = self.load_or_download(did)
        # 替换列名为统一的名称
        data = pandas.json_normalize(
            point['data']['resourceList'][0]['items'], 
            'records',
            ['iid', 'name']
        ).rename(columns={
            'iid': 'cid',
            'name': 'character',
            'finals': 'final',
            'memo': 'note'
        })

        # 清洗数据集特有的错误
        if id == '02135':
            data['final'] = data['final'].str.translate({
                0xf175: 0x0303, # -> COMBINING TILDE
                0xf179: 0x0303, # -> COMBINING TILDE
            })

        # 部分声调被错误转为日期格式，还原成数字
        mask = data['tone'].str.fullmatch(r'\d+年\d+月\d+日', na=False)
        data.loc[mask, 'tone'] = pandas.to_datetime(
            data.loc[mask, 'tone'],
            format=r'%Y年%m月%d日'
        ).dt.dayofyear.astype(str)

        # 个别声调被错误转成浮点数
        data['tone'] = data['tone'].str.replace(r'\.0$', '', regex=True)

        # 清洗读音 IPA
        data['initial'] = preprocessing.clean_initial(
            preprocessing.clean_ipa(data['initial']).str.translate({
                0x00a4: 0x0272, # CURRENCY SIGN -> LATIN SMALL LETTER N WITH LEFT HOOK
                0x00f8: 0x2205, # LATIN SMALL LETTER O WITH STROKE -> EMPTY SET
            })
        )
        data['final'] = preprocessing.clean_final(
            preprocessing.clean_ipa(data['final']).str.translate({
                0xf20d: 0x0264, # -> LATIN SMALL LETTER RAMS HORN
            })
        )
        data['tone'] = preprocessing.clean_tone(data['tone'])
        data.replace('', pandas.NA, inplace=True)

        # drop records without any valid feature value
        no_value = (
            data["cid"].isna()
            | data[["initial", "final", "tone"]].isna().all(axis=1)
        )
        if no_value.any():
            logger.warning(
                f"dropped {no_value.sum()} record(s) without any valid "
                f"feature value of dialect {did}"
            )
            data = data[~no_value]

        data['did'] = did
        return data[[
            "did",
            "cid",
            "character",
            "initial",
            "final",
            "tone",
            "note"
        ]]

    @functools.cached_property
    def dialect_ids(self) -> list[str]:
        """
        从方言调查点信息文件获取方言 ID 列表，如果文件不存在，先从网站下载
        """

        survey = self.load_or_download('survey')
        return pandas.json_normalize(survey['dialectObj'], 'cityList')['_id'] \
            .tolist()

    @functools.cached_property
    def dialects(self) -> pandas.DataFrame:
        return self.get_dialects()

    @functools.cached_property
    def characters(self) -> pandas.DataFrame:
        """
        从方言调查标准文件获取字信息，如果文件不存在，先从网站下载
        """

        standard = self.load_or_download('standard')
        return pandas.json_normalize(standard['words']) \
            .rename(columns={'item': 'character', 'memo': 'note'}) \
            .set_index('cid')[['character', 'note']]

# -*- coding: utf-8 -*-

"""Preprocess dialect pronunciation tables."""

__author__ = "黄艺华 <lernanto@foxmail.com>"


import collections.abc

import pandas


def _join_values(sample: pandas.Series):
    """
    Join the non-missing values of one duplicate sample group with a
    space. A group holding no value joins to a missing value.
    """

    sample = sample.dropna()
    if sample.empty:
        return pandas.NA

    return " ".join(sample.astype(str))


def long_to_wide(
    data: pandas.DataFrame,
    index: str = "did",
    columns: str = "cid",
    values: str | collections.abc.Sequence[str] | None = None,
    aggfunc: str | collections.abc.Callable = "join",
    sort: bool = True,
    **kwargs,
) -> pandas.DataFrame:
    """Convert long-form pronunciation records into a wide table.

    Duplicate index-column combinations are rare and collapsed with
    ``aggfunc`` first, then the remaining unique cells are pivoted by
    :meth:`pandas.DataFrame.pivot_table`. The column groups holding no
    value are kept instead of dropped, so every missing cell is
    replaced with ``fill_value`` when it is given. Records holding no
    ``index`` or ``columns`` value cannot be aligned and are dropped.

    Parameters
    ----------
    data : pandas.DataFrame
        Long-form pronunciation records, holding the ``index``,
        ``columns`` and ``values`` columns.
    index : str, default="did"
        Column used for the output row index.
    columns : str, default="cid"
        Column used for the output column groups.
    values : str, sequence of str or None, default=None
        Column or columns to pivot; a single column name is accepted.
        If ``None``, retain all value columns.
    aggfunc : str or callable, default="join"
        Aggregation function for duplicate index-column combinations.
        It is truly applied only to groups holding more than one
        sample: a single-sample group keeps the sample unchanged and
        a group holding no value yields a missing value, so the
        function must return the sample itself for a single sample
        and a missing value for a group holding no value. Pandas
        built-in aggregation functions or function names can be used
        as long as they satisfy the constraint. ``"join"`` is a
        special one joining the duplicate values with a space,
        skipping the missing ones; a group holding no value joins to
        a missing value.
    sort : bool, default=True
        Whether to sort the row index and the column groups.
    **kwargs
        Additional keyword arguments passed to
        :meth:`pandas.DataFrame.pivot_table`, except ``dropna`` which
        is fixed to ``False``.

    Returns
    -------
    pandas.DataFrame
        Wide-form table. For multiple value columns, feature names are
        placed in the second column-index level.
    """

    if values is None:
        values = [
            name for name in data.columns if name not in (index, columns)
        ]

    # a record holding a missing index or columns value cannot be
    # aligned and is filtered out here instead of being left to the
    # pivot, which would keep it as a missing label under dropna=False
    # below; the rare duplicate index-column combinations are collapsed
    # with the aggregation function in the same concatenation, so the
    # pivot can take the fast built-in "first" aggregation on the
    # remaining unique cells
    valid = data[index].notna() & data[columns].notna()
    dup = data.duplicated(subset=[index, columns], keep=False)
    has_dup = dup.any()
    if has_dup or not valid.all():
        frames = [data.loc[~dup & valid]]
        if has_dup:
            frames.append(
                data.loc[dup & valid].groupby(
                    [index, columns], sort=False, as_index=False
                )[values].agg(
                    _join_values if aggfunc == "join" else aggfunc
                )
            )

        data = pandas.concat(frames, ignore_index=True)

    # pivot_table drops the column groups whose values are all missing
    # by default, so fill_value can never reach them; keep the groups
    # instead and let fill_value fill every missing cell
    kwargs.pop("dropna", None)
    output = data.pivot_table(
        values,
        index=index,
        columns=columns,
        aggfunc="first",
        sort=sort,
        dropna=False,
        **kwargs,
    )

    if output.columns.nlevels > 1:
        output = output.swaplevel(axis=1).reindex(
            pandas.MultiIndex.from_product(
                (output.columns.levels[1], output.columns.levels[0])
            ),
            axis=1,
        )

    return output

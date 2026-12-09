# Authors: The scikit-learn developers
# SPDX-License-Identifier: BSD-3-Clause

from itertools import chain

import numpy as np
import scipy

from sklearn.utils._array_api import (
    _convert_to_numpy,
    _find_matching_floating_dtype,
    _is_numpy_namespace,
    get_namespace_and_device,
)
from sklearn.utils._indexing import safe_indexing
from sklearn.utils._openmp_helpers import _openmp_effective_n_threads
from sklearn.utils.fixes import parse_version, sp_version
from sklearn.utils.parallel import Parallel, delayed


def _nanquantile(X, feature, quantiles):
    """Compute quantiles of a column of `X`, ignoring missing values.

    Parameters
    ----------
    X : array-like of shape (n_samples, n_features)
        Input data.

    feature : int or str
        Column of `X` to compute the quantiles of.

    quantiles : array-like of shape (n_quantiles,)
        Quantiles to compute, each in `[0, 1]`.

    Returns
    -------
    quantiles : ndarray of shape (n_quantiles,)
        The computed quantiles.
    """
    column = np.asarray(safe_indexing(X, feature, axis=1))
    if column.dtype == bool:
        # `np.nanquantile` does not support boolean arrays.
        column = column.astype(np.float64)
    # Use `nanquantile` so that missing values do not propagate to every
    # quantile.
    return np.nanquantile(column, quantiles, axis=0)


def _weighted_percentile(
    array, sample_weight, percentile_rank=50, average=False, xp=None
):
    """Compute the weighted percentile.

    Implement an array API compatible (weighted version) of NumPy's 'inverted_cdf'
    method when `average=False` (default) and 'averaged_inverted_cdf' when
    `average=True`.

    NumPy inputs are handled by `_percentile_columns`. Other array namespaces are
    handled by `scipy.stats.quantile`, which supports weights from SciPy 1.17. With
    an older SciPy, the computation is done with NumPy on CPU and the result is moved
    back to the namespace and device of `array`.

    For an array ordered by increasing values, when the percentile lies exactly on a
    data point:

    * 'inverted_cdf' takes the exact data point.
    * 'averaged_inverted_cdf' takes the average of the exact data point and the one
      above it (this means it gives the same result as `median` for unit weights).

    E.g., for the array [1, 2, 3, 4] the percentile rank at each data point would
    be [25, 50, 75, 100]. Percentile rank 50 lies on '2'. 'average_inverted_cdf'
    computes the average of '2' and '3', making it 'symmetrical' because if you
    reverse the array, rank 50 would fall on '3'. It also matches 'median'.
    On the other hand, 'inverted_cdf', which does not satisfy the symmetry property,
    would give '2'.

    When the requested percentile lies between two data points, both methods return
    the higher data point.
    E.g., for the array [1, 2, 3, 4, 5] the percentile rank at each data point would
    be [20, 40, 60, 80, 100]. Percentile rank 50, lies between '2' and '3'. Taking the
    higher data point is symmetrical because if you reverse the array, 50 would lie
    between '4' and '3'. Both methods match median in this case.

    If `array` is a 2D array, the `values` are selected along axis 0.

    `NaN` values are ignored. If `array` is 2D, this is done in a column-isolated
    manner: a `NaN` in the second column, does not impact the percentile computed for
    the first column even if `sample_weight` is 1D. The percentiles of a column with
    no value of non-zero weight other than `NaN` are `NaN`.

        .. versionchanged:: 1.7
            Supports handling of `NaN` values.

        .. versionchanged:: 1.8
            Supports `average`, which calculates percentile using the
            "averaged_inverted_cdf" method.

    Parameters
    ----------
    array : 1D or 2D array
        Values to take the weighted percentile of.

    sample_weight: 1D or 2D array
        Weights for each value in `array`. Must be same shape as `array` or of shape
        `(array.shape[0],)`.

    percentile_rank: scalar or 1D array, default=50
        The probability level(s) of the percentile(s) to compute, in percent. Must be
        between 0 and 100. If a 1D array, computes all percentiles (along each
        axis 0 if `array` is 2D).

    average : bool, default=False
        If `True`, uses the "averaged_inverted_cdf" quantile method, otherwise
        defaults to "inverted_cdf". "averaged_inverted_cdf" is symmetrical with
        unit `sample_weight`, such that the total of `sample_weight` below or equal to
        `_weighted_percentile(percentile_rank)` is the same as the total of
        `sample_weight` above or equal to `_weighted_percentile(100-percentile_rank)`.
        This symmetry is not guaranteed with non-unit weights.

    xp : array_namespace, default=None
        The standard-compatible namespace for `array`. Default: infer.

    Returns
    -------
    percentile : scalar, 1D array, or 2D array
        Weighted percentile at the requested probability level(s).
        If `array` is 1D and `percentile_rank` is scalar, returns a scalar.
        If `array` is 2D and `percentile_rank` is scalar, returns a 1D array
            of shape `(array.shape[1],)`
        If `array` is 1D and `percentile_rank` is 1D, returns a 1D array
            of shape `(percentile_rank.shape[0],)`
        If `array` is 2D and `percentile_rank` is 1D, returns a 2D array
            of shape `(array.shape[1], percentile_rank.shape[0])`
    """
    xp, _, device = get_namespace_and_device(array)
    # `sample_weight` should follow `array` for dtypes
    floating_dtype = _find_matching_floating_dtype(array, xp=xp)
    array = xp.asarray(array, dtype=floating_dtype, device=device)
    sample_weight = xp.asarray(sample_weight, dtype=floating_dtype, device=device)
    percentile_rank = xp.asarray(percentile_rank, dtype=floating_dtype, device=device)

    n_dim = array.ndim
    if n_dim == 0:
        return array
    if n_dim == 1:
        array = xp.reshape(array, (-1, 1))

    n_dim_percentile = percentile_rank.ndim
    if n_dim_percentile == 0:
        percentile_rank = xp.reshape(percentile_rank, (1,))

    if _is_numpy_namespace(xp):
        result = _percentile_columns(array, percentile_rank, sample_weight, average)
    elif sp_version >= parse_version("1.17"):
        if sample_weight.ndim == 1:
            sample_weight = xp.reshape(sample_weight, (-1, 1))
        result = scipy.stats.quantile(
            array,
            xp.reshape(percentile_rank, (-1, 1)) / 100,
            method="averaged_inverted_cdf" if average else "inverted_cdf",
            axis=0,
            nan_policy="omit",
            keepdims=True,
            weights=xp.broadcast_to(sample_weight, array.shape),
        ).T
    else:
        result = _percentile_columns(
            _convert_to_numpy(array, xp),
            _convert_to_numpy(percentile_rank, xp),
            _convert_to_numpy(sample_weight, xp),
            average,
        )
        result = xp.asarray(result, device=device)

    if n_dim_percentile == 0:
        result = result[..., 0]

    return result[0, ...] if n_dim == 1 else result


def _percentile_columns(
    X, percentile_rank, sample_weight=None, average=False, max_n_threads=None
):
    """Compute the percentiles of each column of a NumPy array.

    This implements the "inverted_cdf" (`average=False`) and "averaged_inverted_cdf"
    (`average=True`) methods of `np.percentile`, with support for sample weights.
    Missing values and samples with a zero weight are ignored.

    Each column is sorted on its own, and the columns are spread over threads when
    `X` is large enough.

    Parameters
    ----------
    X : ndarray of shape (n_samples, n_features)
        Values to take the percentiles of.

    percentile_rank : ndarray of shape (n_percentiles,)
        The probability levels of the percentiles to compute, in percent.

    sample_weight : ndarray of shape (n_samples,) or (n_samples, n_features), \
            default=None
        Weights of the samples. If None, all the samples have the same weight.

    average : bool, default=False
        Whether to use the "averaged_inverted_cdf" method instead of "inverted_cdf".

    max_n_threads : int, default=None
        The maximum number of threads to use, see `_map_columns`.

    Returns
    -------
    percentiles : ndarray of shape (n_features, n_percentiles)
        The percentiles of each column. They are NaN for a column with no value to
        take the percentiles of.
    """
    weights_per_column = sample_weight is not None and sample_weight.ndim == 2

    def column_percentiles(column, feature_idx):
        column_weight = (
            sample_weight[:, feature_idx] if weights_per_column else sample_weight
        )
        column, column_weight = _sort_1d(column, column_weight)
        if column.shape[0] == 0:
            return np.full(percentile_rank.shape[0], np.nan, dtype=column.dtype)
        return _percentile_1d_sorted(column, percentile_rank, column_weight, average)

    return np.stack(_map_columns(column_percentiles, X, max_n_threads=max_n_threads))


def _map_columns(func, X, columns=None, max_n_threads=None):
    """Call `func(X[:, j], j)` for each column `j`, with threads when `X` is large.

    `func` must spend most of its time in code that releases the GIL, sorting with
    NumPy for instance.

    Parameters
    ----------
    func : callable
        Called with a column of `X` and its index.

    X : ndarray of shape (n_samples, n_features)
        The data to map over.

    columns : sequence of int, default=None
        The indices of the columns to map over. If None, all the columns.

    max_n_threads : int, default=None
        The maximum number of threads to use. `_openmp_effective_n_threads` is called
        with this value to determine the upper bound. Fewer threads are used on small
        inputs.

    Returns
    -------
    results : list
        The return value of `func` for each column of `columns`.
    """
    if columns is None:
        columns = range(X.shape[1])
    n_columns = len(columns)
    # Starting joblib threads is expensive: only use one per ~1M values. This
    # heuristic might need to be re-tuned if the overhead of joblib's threading
    # backend gets lower.
    n_threads = min((n_columns * X.shape[0]) // 1_000_000, n_columns)
    if n_threads > 1:
        n_threads = min(n_threads, _openmp_effective_n_threads(max_n_threads))
    if n_threads <= 1:
        return _map_columns_chunk(func, X, columns)

    # joblib has a significant overhead per task: submit chunks of columns rather
    # than single columns. A few chunks per thread keep the load balanced when
    # columns or cores are uneven.
    n_chunks = min(n_columns, 4 * n_threads)
    results = Parallel(n_jobs=n_threads, backend="threading")(
        delayed(_map_columns_chunk)(func, X, chunk)
        for chunk in np.array_split(np.asarray(columns), n_chunks)
    )
    return list(chain.from_iterable(results))


def _map_columns_chunk(func, X, columns):
    return [func(X[:, feature_idx], feature_idx) for feature_idx in columns]


def _sort_1d(array, sample_weight=None):
    """Sort the values of a 1D array, without the ones to ignore in percentiles.

    Parameters
    ----------
    array : ndarray of shape (n_samples,)
        The values to sort.

    sample_weight : ndarray of shape (n_samples,), default=None
        Weights of the samples.

    Returns
    -------
    sorted_array : ndarray of shape (n_kept,)
        The sorted values of `array`, in a new contiguous array, without the missing
        values and the values with a zero weight.

    sorted_weight : ndarray of shape (n_kept,) or None
        The weights of the values of `sorted_array`, or None if `sample_weight` is
        None.
    """
    if sample_weight is None:
        array = np.sort(array)
        # Missing values are sorted last.
        return array[: np.searchsorted(array, np.nan)], None

    # Filter before sorting: the plateaus that zero weights leave in the cumulated
    # weights would have to be skipped otherwise, and argsort is much slower with
    # missing values (which is not the case of sort).
    kept = sample_weight != 0
    kept &= ~np.isnan(array)
    if not kept.all():
        array = array[kept]
        sample_weight = sample_weight[kept]
    else:
        # Reordering a column of a C-ordered array with `sorted_idx` is slow.
        array = np.ascontiguousarray(array)

    sorted_idx = np.argsort(array)
    return array[sorted_idx], sample_weight[sorted_idx]


def _percentile_1d_sorted(array, percentile_rank, sample_weight=None, average=False):
    """Compute the percentiles of a sorted 1D array.

    This implements the "inverted_cdf" (`average=False`) and "averaged_inverted_cdf"
    (`average=True`) methods of `np.percentile`, with support for sample weights.

    Parameters
    ----------
    array : ndarray of shape (n_samples,)
        Sorted floating point values, without missing values. Must not be empty.

    percentile_rank : ndarray of shape (n_percentiles,)
        The probability levels of the percentiles to compute, in percent.

    sample_weight : ndarray of shape (n_samples,), default=None
        Weights of the values of `array`, all strictly positive. If None, all the
        values have the same weight.

    average : bool, default=False
        Whether to use the "averaged_inverted_cdf" method instead of "inverted_cdf".

    Returns
    -------
    percentiles : ndarray of shape (n_percentiles,)
        The percentiles of `array`.
    """
    max_idx = array.shape[0] - 1
    # `target` is the cumulated weight to reach for each percentile, `indices` is the
    # first index where the cumulated weight reaches it.
    if sample_weight is None:
        target = percentile_rank / 100 * array.shape[0]
        indices = np.ceil(target).astype(np.intp) - 1
    else:
        weight_cdf = np.cumsum(sample_weight, dtype=array.dtype)
        target = percentile_rank / 100 * weight_cdf[-1]
        indices = np.searchsorted(weight_cdf, target)
    # `indices` is -1 for `percentile_rank=0` without weights, and can be
    # `max_idx + 1` with weights due to floating point errors.
    percentiles = array[np.clip(indices, 0, max_idx)]
    if not average:
        return percentiles

    # When the cumulated weight is exactly the target, the percentile is the average
    # of this value and the next one.
    if sample_weight is None:
        is_exact = target == np.floor(target)
    else:
        is_exact = (
            weight_cdf[np.clip(indices, 0, max_idx)] - target
            <= np.finfo(array.dtype).eps
        )
    next_values = array[np.clip(indices + 1, 0, max_idx)]
    return np.where(is_exact, (percentiles + next_values) / 2, percentiles)

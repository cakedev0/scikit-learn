# Authors: The scikit-learn developers
# SPDX-License-Identifier: BSD-3-Clause

from cython cimport floating

from sklearn.utils._typedefs cimport float64_t, intp_t


def _scatter_nonzero_splines(
    floating[:, :] out,
    const float64_t[:, ::1] data,
    const intp_t[::1] offsets,
    intp_t n_splines,
):
    """Write the non-zero B-splines of each sample into a dense block.

    Parameters
    ----------
    out : ndarray of shape (n_samples, n_cols), initialized with zeros
        The columns of the output for one feature, with n_cols <= n_splines.
        Splines with an index >= n_cols are dropped.

    data : ndarray of shape (n_samples, degree + 1)
        The values of the consecutive non-zero B-splines of each sample.

    offsets : ndarray of shape (n_samples,)
        The index of the first non-zero B-spline of each sample.

    n_splines : int
        Indices >= n_splines wrap around, for periodic splines.
    """
    cdef:
        intp_t n_cols = out.shape[1]
        intp_t i, j, col

    with nogil:
        for i in range(data.shape[0]):
            for j in range(data.shape[1]):
                col = offsets[i] + j
                if col >= n_splines:
                    col -= n_splines
                if col < n_cols:
                    out[i, col] += data[i, j]

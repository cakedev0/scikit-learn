"""Multi-threaded loss and gradient of linear classifiers on dense data.

Each evaluation is a single OpenMP parallel region. The samples are split into blocks
that fit in the L2 cache, and one thread computes all the steps for a block:

    raw_prediction = X_block @ weights.T + intercept
    loss, gradient_pointwise = pointwise loss and gradient of raw_prediction
    gradient += gradient_pointwise.T @ X_block

so `X_block` is read from the main memory only once per evaluation.
"""

# Authors: The scikit-learn developers
# SPDX-License-Identifier: BSD-3-Clause

from cython cimport floating
from cython.parallel cimport parallel, prange
from libc.math cimport exp, fabs, log
from libc.stdlib cimport free, malloc

import numpy as np

from sklearn.utils._cython_blas cimport NoTrans, RowMajor, Trans, _gemm
from sklearn.utils._openmp_helpers cimport omp_get_thread_num

# Target size of `X_block`, to fit in the L2 cache.
cdef int BLOCK_BYTES = 256 * 1024


def _get_block_size(int n_features, int itemsize):
    return min(max(BLOCK_BYTES // (max(n_features, 1) * itemsize), 64), 1024)


# TODO: replace _raw_prediction_block and _add_gradient_block by _gemv when the minimum
# supported version of scipy bundles an OpenBLAS with
# https://github.com/OpenMathLib/OpenBLAS/pull/6105. Before it, each call to gemv takes
# a global lock, which is slow when many threads call it on small blocks.
cdef inline void _raw_prediction_block(
    const floating* X,
    int n_samples,
    int n_features,
    const floating* weights,
    double intercept,
    double* raw_prediction,
) noexcept nogil:
    """raw_prediction = X @ weights + intercept"""
    cdef:
        int i, j
        int n_unrolled = n_samples - n_samples % 4
        const floating *x0
        const floating *x1
        const floating *x2
        const floating *x3
        double s0, s1, s2, s3

    # 4 samples at a time: 4 independent sums, to not wait on the latency of one.
    for i in range(0, n_unrolled, 4):
        x0 = X + <size_t> i * n_features
        x1 = x0 + n_features
        x2 = x1 + n_features
        x3 = x2 + n_features
        s0 = s1 = s2 = s3 = intercept
        for j in range(n_features):
            s0 += x0[j] * weights[j]
            s1 += x1[j] * weights[j]
            s2 += x2[j] * weights[j]
            s3 += x3[j] * weights[j]
        raw_prediction[i] = s0
        raw_prediction[i + 1] = s1
        raw_prediction[i + 2] = s2
        raw_prediction[i + 3] = s3

    for i in range(n_unrolled, n_samples):
        x0 = X + <size_t> i * n_features
        s0 = intercept
        for j in range(n_features):
            s0 += x0[j] * weights[j]
        raw_prediction[i] = s0


cdef inline void _add_gradient_block(
    const floating* X,
    int n_samples,
    int n_features,
    const double* gradient_pointwise,
    double* gradient,
) noexcept nogil:
    """gradient += X.T @ gradient_pointwise"""
    cdef:
        int i, j
        int n_unrolled = n_samples - n_samples % 4
        const floating *x0
        const floating *x1
        const floating *x2
        const floating *x3
        double g0, g1, g2, g3

    for i in range(0, n_unrolled, 4):
        x0 = X + <size_t> i * n_features
        x1 = x0 + n_features
        x2 = x1 + n_features
        x3 = x2 + n_features
        g0 = gradient_pointwise[i]
        g1 = gradient_pointwise[i + 1]
        g2 = gradient_pointwise[i + 2]
        g3 = gradient_pointwise[i + 3]
        for j in range(n_features):
            gradient[j] += g0 * x0[j] + g1 * x1[j] + g2 * x2[j] + g3 * x3[j]

    for i in range(n_unrolled, n_samples):
        x0 = X + <size_t> i * n_features
        g0 = gradient_pointwise[i]
        for j in range(n_features):
            gradient[j] += g0 * x0[j]


cdef inline double _half_binomial_block(
    int n_samples,
    const floating* y,
    const floating* sample_weight,
    double* raw_prediction,
    double* gradient_intercept,
) noexcept nogil:
    """Return the sum of the losses, replace raw_prediction by the pointwise gradient"""
    cdef:
        int i
        double raw, exp_neg, one_plus_exp, loss_i, grad_i
        double loss = 0
        double grad_sum = 0

    for i in range(n_samples):
        raw = raw_prediction[i]
        exp_neg = exp(-fabs(raw))
        one_plus_exp = 1 + exp_neg
        # log1p(exp_neg), with log because it is faster than log1p. The second term
        # corrects the rounding error of 1 + exp_neg.
        loss_i = log(one_plus_exp) + (exp_neg - (one_plus_exp - 1)) / one_plus_exp
        # loss = log(1 + exp(raw)) - y * raw
        #      = max(raw, 0) + log1p(exp(-|raw|)) - y * raw
        # gradient = expit(raw) - y
        if raw > 0:
            loss_i += (1 - y[i]) * raw
            grad_i = ((1 - y[i]) - y[i] * exp_neg) / one_plus_exp
        else:
            loss_i -= y[i] * raw
            grad_i = ((1 - y[i]) * exp_neg - y[i]) / one_plus_exp
        if sample_weight != NULL:
            loss_i *= sample_weight[i]
            grad_i *= sample_weight[i]
        loss += loss_i
        grad_sum += grad_i
        raw_prediction[i] = grad_i

    gradient_intercept[0] += grad_sum
    return loss


cdef inline double _half_multinomial_block(
    int n_samples,
    int n_classes,
    const floating* y,
    const floating* sample_weight,
    const double* intercept,
    floating* raw_prediction,
    double* proba,
    double* gradient_intercept,
) noexcept nogil:
    """Return the sum of the losses, replace raw_prediction by the pointwise gradient

    `proba` is a buffer of size n_classes.
    """
    cdef:
        int i, k, label
        floating* raw
        double max_raw, sum_exp, loss_i, grad_ik
        double weight = 1
        double loss = 0

    for i in range(n_samples):
        raw = raw_prediction + <size_t> i * n_classes
        label = <int> y[i]
        if sample_weight != NULL:
            weight = sample_weight[i]

        for k in range(n_classes):
            proba[k] = raw[k] + intercept[k]
        max_raw = proba[0]
        for k in range(1, n_classes):
            if proba[k] > max_raw:
                max_raw = proba[k]
        # loss = log(sum_k exp(raw_k)) - raw_label
        loss_i = max_raw - proba[label]
        sum_exp = 0
        for k in range(n_classes):
            proba[k] = exp(proba[k] - max_raw)
            sum_exp += proba[k]
        loss += weight * (loss_i + log(sum_exp))

        # gradient_k = proba_k - (label == k)
        for k in range(n_classes):
            grad_ik = weight * (proba[k] / sum_exp - (label == k))
            gradient_intercept[k] += grad_ik
            raw[k] = <floating> grad_ik

    return loss


def half_binomial_loss_gradient(
    const floating[:, ::1] X,
    const floating[::1] y,
    const floating[::1] sample_weight,
    const floating[::1] weights,
    double intercept,
    int n_threads,
):
    """Sum over the samples of the half binomial loss, and its gradient.

    Returns
    -------
    loss : float

    gradient : ndarray of shape (n_features + 1,)
        Gradient with respect to the weights, then to the intercept.
    """
    cdef:
        int n_samples = X.shape[0]
        int n_features = X.shape[1]
        int block_size = _get_block_size(n_features, sizeof(floating))
        int n_blocks = (n_samples + block_size - 1) // block_size
        int b, start, n, thread_idx
        double* raw_prediction
        double* gradient
        # Partial sums of each thread, reduced at the end.
        double[::1] losses = np.zeros(n_threads)
        double[:, ::1] gradients = np.zeros((n_threads, n_features + 1))

    with nogil, parallel(num_threads=n_threads):
        thread_idx = omp_get_thread_num()
        gradient = &gradients[thread_idx, 0]
        raw_prediction = <double*> malloc(block_size * sizeof(double))

        # The static schedule makes the result deterministic for a given n_threads.
        for b in prange(n_blocks, schedule="static"):
            start = b * block_size
            n = min(block_size, n_samples - start)
            _raw_prediction_block(
                &X[start, 0], n, n_features, &weights[0], intercept, raw_prediction
            )
            losses[thread_idx] += _half_binomial_block(
                n,
                &y[start],
                &sample_weight[start] if sample_weight is not None else NULL,
                raw_prediction,
                &gradient[n_features],
            )
            _add_gradient_block(&X[start, 0], n, n_features, raw_prediction, gradient)

        free(raw_prediction)

    return np.sum(losses), np.sum(gradients, axis=0)


def half_multinomial_loss_gradient(
    const floating[:, ::1] X,
    const floating[::1] y,
    const floating[::1] sample_weight,
    const floating[:, ::1] weights,
    const double[::1] intercept,
    int n_threads,
):
    """Sum over the samples of the half multinomial loss, and its gradient.

    BLAS must be limited to 1 thread by the caller.

    Returns
    -------
    loss : float

    gradient : ndarray of shape (n_classes, n_features + 1)
        Gradient with respect to the weights, then to the intercepts.
    """
    cdef:
        int n_samples = X.shape[0]
        int n_features = X.shape[1]
        int n_classes = weights.shape[0]
        int block_size = _get_block_size(n_features, sizeof(floating))
        int n_blocks = (n_samples + block_size - 1) // block_size
        int b, k, j, start, n, thread_idx
        floating* raw_prediction
        floating* gradient_block
        double* proba
        # Partial sums of each thread, reduced at the end.
        double[::1] losses = np.zeros(n_threads)
        double[:, :, ::1] gradients = np.zeros((n_threads, n_classes, n_features))
        double[:, ::1] gradients_intercept = np.zeros((n_threads, n_classes))

    with nogil, parallel(num_threads=n_threads):
        thread_idx = omp_get_thread_num()
        raw_prediction = <floating*> malloc(
            <size_t> block_size * n_classes * sizeof(floating)
        )
        gradient_block = <floating*> malloc(
            <size_t> n_classes * n_features * sizeof(floating)
        )
        proba = <double*> malloc(n_classes * sizeof(double))

        # The static schedule makes the result deterministic for a given n_threads.
        for b in prange(n_blocks, schedule="static"):
            start = b * block_size
            n = min(block_size, n_samples - start)
            # raw_prediction = X_block @ weights.T
            _gemm(
                RowMajor, NoTrans, Trans, n, n_classes, n_features,
                1, &X[start, 0], n_features, &weights[0, 0], n_features,
                0, raw_prediction, n_classes,
            )
            losses[thread_idx] += _half_multinomial_block(
                n,
                n_classes,
                &y[start],
                &sample_weight[start] if sample_weight is not None else NULL,
                &intercept[0],
                raw_prediction,
                proba,
                &gradients_intercept[thread_idx, 0],
            )
            # gradient_block = gradient_pointwise.T @ X_block
            _gemm(
                RowMajor, Trans, NoTrans, n_classes, n_features, n,
                1, raw_prediction, n_classes, &X[start, 0], n_features,
                0, gradient_block, n_features,
            )
            for k in range(n_classes):
                for j in range(n_features):
                    gradients[thread_idx, k, j] += gradient_block[k * n_features + j]

        free(raw_prediction)
        free(gradient_block)
        free(proba)

    return np.sum(losses), np.concatenate(
        [np.sum(gradients, axis=0), np.sum(gradients_intercept, axis=0)[:, None]],
        axis=1,
    )

"""Control sparse interface based on config"""

# Authors: The scikit-learn developers
# SPDX-License-Identifier: BSD-3-Clause

import scipy as sp

from sklearn._config import get_config

# {type: whether its instances are sparse arrays or matrices}. Types are never
# removed, there are only a few of them in a process.
_IS_SPARSE_TYPE = {}


def _issparse(x):
    """Same as `scipy.sparse.issparse(x)`, computed once per type.

    `scipy.sparse.issparse` is an `isinstance` check with an abstract base
    class, which takes a lock shared by all threads: on free-threaded Python,
    it collapses when many threads validate inputs at the same time
    (python/cpython#157526). What it returns only depends on the type of `x`.
    """
    x_type = type(x)
    try:
        return _IS_SPARSE_TYPE[x_type]
    except KeyError:
        is_sparse = _IS_SPARSE_TYPE[x_type] = bool(sp.sparse.issparse(x))
        return is_sparse


def _align_api_if_sparse(X):
    """
    Convert to sparse interface as set in config.

    Input can be dense or sparse.
    If sparse, convert to sparse_interface indicated by get_config.
    Otherwise, return X unchanged.
    """
    if not sp.sparse.issparse(X):
        return X

    config_sparse_interface = get_config()["sparse_interface"]

    # there are only two sparse interfaces: sparray and spmatrix
    if config_sparse_interface == "sparray":
        if sp.sparse.isspmatrix(X):
            # Fundamental code to switch to sparray in any format
            return getattr(sp.sparse, X.format + "_array")(X)
        return X
    elif config_sparse_interface == "spmatrix":
        if sp.sparse.isspmatrix(X):
            return X
        # Fundamental code to switch to spmatrix in any format
        return getattr(sp.sparse, X.format + "_matrix")(X)
    else:
        raise ValueError(
            f'Config "sparse_interface" is {config_sparse_interface}. '
            'It should be either "sparray" or "spmatrix".'
        )

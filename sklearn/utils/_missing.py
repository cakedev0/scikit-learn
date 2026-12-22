# Authors: The scikit-learn developers
# SPDX-License-Identifier: BSD-3-Clause

import sys
from math import isnan
from numbers import Real


def is_scalar_nan(x):
    """Test if x is NaN.

    This function is meant to overcome the issue that np.isnan does not allow
    non-numerical types as input, and that np.nan is not float('nan').

    Parameters
    ----------
    x : any type
        Any scalar value.

    Returns
    -------
    bool
        Returns true if x is NaN, and false otherwise.

    Examples
    --------
    >>> import numpy as np
    >>> from sklearn.utils._missing import is_scalar_nan
    >>> is_scalar_nan(np.nan)
    True
    >>> is_scalar_nan(float("nan"))
    True
    >>> is_scalar_nan(None)
    False
    >>> is_scalar_nan("")
    False
    >>> is_scalar_nan([np.nan])
    False
    """
    # Concrete types first: `isinstance` with an ABC (`Real`) takes a lock on the
    # caches of the ABC, which collapses when many threads call it at the same
    # time on free-threaded Python (python/cpython#157526).
    if isinstance(x, float):
        return isnan(x)
    if x is None or isinstance(x, (str, bytes, int)):
        return False
    return isinstance(x, Real) and isnan(x)


_NO_PANDAS_NA = object()


def is_pandas_na(x):
    """Test if x is pandas.NA.

    We intentionally do not use this function to return `True` for `pd.NA` in
    `is_scalar_nan`, because estimators that support `pd.NA` are the exception
    rather than the rule at the moment. When `pd.NA` is more universally
    supported, we may reconsider this decision.

    Parameters
    ----------
    x : any type
        The input value to test.

    Returns
    -------
    boolean
        True if `x` is `pandas.NA`, False otherwise.
    """
    # Not an import statement: it takes locks shared by all threads each time
    # it runs. If pandas isn't imported, `x` can't be `pandas.NA`.
    pandas = sys.modules.get("pandas")
    return pandas is not None and x is getattr(pandas, "NA", _NO_PANDAS_NA)

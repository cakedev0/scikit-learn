"""Customizations of :mod:`joblib` and :mod:`threadpoolctl` tools for scikit-learn
usage.
"""

# Authors: The scikit-learn developers
# SPDX-License-Identifier: BSD-3-Clause

import functools
import itertools
import sys
import threading
import warnings
from contextlib import contextmanager, nullcontext

import joblib
import threadpoolctl
from threadpoolctl import ThreadpoolController

from sklearn._config import config_context, get_config, set_config
from sklearn.externals._packaging.version import parse as parse_version

# Global threadpool controller instance that can be used to locally limit the number of
# threads without looping through all shared libraries every time.
# It should not be accessed directly and _get_threadpool_controller should be used
# instead.
_threadpool_controller = None

# With context-aware warnings (Python >= 3.14, on by default on free-threaded
# builds), each context has its own warning filters. Otherwise, they are
# process-wide.
_CONTEXT_AWARE_WARNINGS = getattr(sys.flags, "context_aware_warnings", False)

# Tells whether a task runs where it was dispatched: unpickling a task gives it
# a new object, so pickled tasks never match.
_PROCESS_TOKEN = object()


def _get_warning_filters():
    """Return the warning filters of the current context."""
    # In free-threading Python >= 3.14, warnings filters are managed through a
    # ContextVar and warnings.filters is not modified inside a
    # warnings.catch_warnings context. You need to use warnings._get_filters().
    # For more details, see
    # https://docs.python.org/3.14/whatsnew/3.14.html#concurrent-safe-warnings-control
    filters_func = getattr(warnings, "_get_filters", None)
    return filters_func() if filters_func is not None else warnings.filters


# Dunder attributes that `_FunctionMetadata` takes from the wrapped function.
_WRAPPER_ATTRIBUTES = frozenset(
    functools.WRAPPER_ASSIGNMENTS
    + ("__annotations__", "__defaults__", "__kwdefaults__")
) - {"__module__", "__doc__"}


def _with_config_and_warning_filters(delayed_func, config, warning_filters):
    """Helper function that intends to attach a config to a delayed function."""
    if hasattr(delayed_func, "with_config_and_warning_filters"):
        return delayed_func.with_config_and_warning_filters(config, warning_filters)
    else:
        warnings.warn(
            (
                "`sklearn.utils.parallel.Parallel` needs to be used in "
                "conjunction with `sklearn.utils.parallel.delayed` instead of "
                "`joblib.delayed` to correctly propagate the scikit-learn "
                "configuration to the joblib workers."
            ),
            UserWarning,
        )
        return delayed_func


class Parallel(joblib.Parallel):
    """Tweak of :class:`joblib.Parallel` that propagates the scikit-learn configuration.

    This subclass of :class:`joblib.Parallel` ensures that the active configuration
    (thread-local) of scikit-learn is propagated to the parallel workers for the
    duration of the execution of the parallel tasks.

    The API does not change and you can refer to :class:`joblib.Parallel`
    documentation for more details.

    .. versionadded:: 1.3
    """

    def __call__(self, iterable):
        """Dispatch the tasks and return the results.

        Parameters
        ----------
        iterable : iterable
            Iterable containing tuples of (delayed_function, args, kwargs) that should
            be consumed.

        Returns
        -------
        results : list
            List of results of the tasks.
        """
        # Capture the thread-local scikit-learn configuration at the time
        # Parallel.__call__ is issued since the tasks can be dispatched
        # in a different thread depending on the backend and on the value of
        # pre_dispatch and n_jobs.
        config = get_config()
        warning_filters = _get_warning_filters()

        iterable_with_config_and_warning_filters = (
            (
                _with_config_and_warning_filters(delayed_func, config, warning_filters),
                args,
                kwargs,
            )
            for delayed_func, args, kwargs in iterable
        )
        return super().__call__(iterable_with_config_and_warning_filters)


# remove when https://github.com/joblib/joblib/issues/1071 is fixed
def delayed(function):
    """Decorator used to capture the arguments of a function.

    This alternative to `joblib.delayed` is meant to be used in conjunction
    with `sklearn.utils.parallel.Parallel`. The latter captures the scikit-
    learn configuration by calling `sklearn.get_config()` in the current
    thread, prior to dispatching the first task. The captured configuration is
    then propagated and enabled for the duration of the execution of the
    delayed function in the joblib workers.

    .. versionchanged:: 1.3
       `delayed` was moved from `sklearn.utils.fixes` to `sklearn.utils.parallel`
       in scikit-learn 1.3.

    Parameters
    ----------
    function : callable
        The function to be delayed.

    Returns
    -------
    output: tuple
        Tuple containing the delayed function, the positional arguments, and the
        keyword arguments.
    """

    return _Delayed(function)


class _FunctionMetadata:
    """Give access to the metadata of the wrapped function, without copying it.

    Stands for `functools.wraps`, which reads the attributes of the function.
    The function is shared by all the threads that dispatch tasks, and reading
    its attributes takes a lock on it on free-threaded Python: with many
    threads, the dispatch collapses.
    """

    function = None

    @property
    def __wrapped__(self):
        return self.function

    def __getattr__(self, name):
        function = self.__dict__.get("function")
        if (
            function is None
            or name.startswith("__")
            and name not in _WRAPPER_ATTRIBUTES
        ):
            raise AttributeError(name)
        return getattr(function, name)


class _Delayed(_FunctionMetadata):
    """Capture the arguments of a function: see `delayed`."""

    def __init__(self, function):
        self.function = function

    def __call__(self, *args, **kwargs):
        return _FuncWrapper(self.function), args, kwargs


class _FuncWrapper(_FunctionMetadata):
    """Load the global configuration before calling the function."""

    # Set by sklearn's Parallel. They stay None when the task is dispatched by
    # joblib's Parallel.
    config = None
    warning_filters = None
    _process_token = None

    def __init__(self, function):
        self.function = function

    def with_config_and_warning_filters(self, config, warning_filters):
        self.config = config
        self.warning_filters = warning_filters
        self._process_token = _PROCESS_TOKEN
        return self

    def __call__(self, *args, **kwargs):
        config = self.config
        if config is None:
            warnings.warn(
                (
                    "`sklearn.utils.parallel.delayed` should be used with"
                    " `sklearn.utils.parallel.Parallel` to make it possible to"
                    " propagate the scikit-learn configuration of the current thread to"
                    " the joblib workers."
                ),
                UserWarning,
            )
            config = {}

        with config_context(**config), self._warning_filters_context():
            return self.function(*args, **kwargs)

    def _warning_filters_context(self):
        """Context that sets the caller's warning filters if the task needs them."""
        if self.warning_filters is None:
            # The caller's filters are unknown.
            return nullcontext()
        if _CONTEXT_AWARE_WARNINGS:
            # Each context has its own filters. The caller's thread, and threads
            # that inherit the caller's context (the default on free-threaded
            # builds), already have the caller's filters.
            if _get_warning_filters() is self.warning_filters:
                return nullcontext()
        elif self._process_token is _PROCESS_TOKEN:
            # The filters are shared by all the threads of the process. Setting
            # them in a task would need catch_warnings, which isn't thread-safe:
            # tasks of other threads (or other callers) leaving it out of order
            # leave stale or partially reset filters behind. So the task uses the
            # filters active when it runs, even if the caller changed them since
            # Parallel was called (e.g. with a generator output).
            return nullcontext()
        return _set_warning_filters(self.warning_filters)


@contextmanager
def _set_warning_filters(warning_filters):
    """Set the warning filters for the duration of the context."""
    with warnings.catch_warnings():
        # TODO is there a simpler way that resetwarnings+ filterwarnings?
        warnings.resetwarnings()
        warning_filter_keys = ["action", "message", "category", "module", "lineno"]
        for filter_args in warning_filters:
            this_warning_filter_dict = {
                k: v for k, v in zip(warning_filter_keys, filter_args) if v is not None
            }

            # Some small discrepancy between warnings filters and what
            # filterwarnings expect. simplefilter is more lenient, e.g.
            # accepts a tuple as category. We try simplefilter first and
            # use filterwarnings in more complicated cases
            if (
                "message" not in this_warning_filter_dict
                and "module" not in this_warning_filter_dict
            ):
                warnings.simplefilter(**this_warning_filter_dict, append=True)
            else:
                # 'message' and 'module' are most of the time regex.Pattern but
                # can be str as well and filterwarnings wants a str
                for special_key in ["message", "module"]:
                    this_value = this_warning_filter_dict.get(special_key)
                    if this_value is not None and not isinstance(this_value, str):
                        this_warning_filter_dict[special_key] = this_value.pattern

                warnings.filterwarnings(**this_warning_filter_dict, append=True)

        yield


if parse_version(threadpoolctl.__version__) >= parse_version("3.8"):
    _ThreadpoolController = ThreadpoolController
else:
    # TODO: remove when the minimum version of threadpoolctl is 3.8
    class _ThreadpoolController(ThreadpoolController):
        """ThreadpoolController with `limits="sequential_blas_under_openmp"` fixed.

        With threadpoolctl < 3.8, this option leaves all the BLAS libraries unlimited
        as soon as OpenBLAS is loaded, whatever its threading layer. This overrides the
        private method behind it with its threadpoolctl 3.8 version.
        """

        def _get_params_for_sequential_blas_under_openmp(self):
            # select() matches any of its kwargs: chain two calls to require both.
            if (  # pragma: no cover
                self.select(internal_api="openblas")
                .select(threading_layer="openmp")
                .lib_controllers
            ):
                # Don't change anything: OpenBLAS is already sequential when it is
                # called from an OpenMP parallel region, and limiting it would also
                # limit the OpenMP parallel regions of the calling thread.
                return {"limits": None, "user_api": None}
            return {"limits": 1, "user_api": "blas"}


def _parallel_thread_map(n_jobs, func, *iterables):
    """
    Like `map(..)`, but uses threads to run in parallel.

    Aims for minimal overhead, to maximize the cases where it improves performance.

    Parameters
    ----------
    n_jobs : int or None
        The maximum number of concurrently running jobs, i.e. the number of worker
        threads. ``None`` means 1 unless in a :obj:`joblib.parallel_backend` context.
        ``-1`` means using all processors. See :term:`Glossary <n_jobs>`
        for more details.

    func : callable function
        Called with each value in the iterable as arguments.

    *iterables : iterables of values
        Each value will be passed to func.

    Returns
    -------
    results : Iterable
        Results of calling `func(*values)` for each set of values from the input
        iterables. With ``n_jobs == 1`` the calls are made lazily: iterate over all
        values to ensure they all ran.
    """
    n_jobs = joblib.effective_n_jobs(n_jobs)
    if n_jobs == 1:
        # Run sequentially:
        return map(func, *iterables)

    tasks = list(zip(*iterables))
    n_threads = min(n_jobs, len(tasks))
    if n_threads <= 1:
        return itertools.starmap(func, tasks)

    # Plain threads rather than `ThreadPoolExecutor`: its `submit` takes a lock
    # shared by all the executors of the process for each task, which makes
    # concurrent calls of this function wait for each other on free-threaded
    # Python.
    config = get_config()
    results = [None] * len(tasks)
    errors = []
    remaining = iter(enumerate(tasks))
    remaining_lock = threading.Lock()

    # Local import: sklearn.utils.fixes imports this module.
    from sklearn.utils.fixes import _is_gil_enabled

    # With the GIL, starting a thread waits for the GIL held by the threads
    # already running tasks: no thread runs a task before all are started.
    # Not without the GIL: threads that run as soon as they start are each
    # placed on an idle CPU, while threads all woken at once are crowded onto a
    # few CPUs by the OS scheduler.
    all_started = threading.Barrier(n_threads) if _is_gil_enabled() else None

    def run_tasks(in_new_thread):
        try:
            if in_new_thread:
                set_config(**config)
            if all_started is not None:
                all_started.wait()
            while not errors:
                with remaining_lock:
                    index, task = next(remaining, (None, None))
                if index is None:
                    break
                results[index] = func(*task)
        except BaseException as error:
            errors.append(error)
            if all_started is not None:
                all_started.abort()

    threads = [
        threading.Thread(target=run_tasks, args=(True,)) for _ in range(n_threads - 1)
    ]
    try:
        for thread in threads:
            thread.start()
    except BaseException as error:
        # The barrier would otherwise wait for the threads that did not start.
        errors.append(error)
        if all_started is not None:
            all_started.abort()
    # The calling thread takes its share of the tasks instead of waiting.
    run_tasks(False)
    for thread in threads:
        if thread.ident is not None:
            thread.join()
    if errors:
        real_errors = [
            error
            for error in errors
            if not isinstance(error, threading.BrokenBarrierError)
        ]
        raise (real_errors or errors)[0]
    return iter(results)


def _joblib_backend_is_set():
    """Whether a joblib backend other than threads is set by `parallel_config`.

    Used to respect a backend explicitly chosen by the user (e.g. to run on a
    cluster) when :func:`_parallel_thread_map` would otherwise be used. A
    thread-based backend doesn't count: `_parallel_thread_map` uses threads
    too, and takes its number of threads from the active backend.
    """
    # joblib has no public API for this: read the config of the active
    # `parallel_config` / `parallel_backend` context.
    default_config = joblib.parallel.default_parallel_config
    config = getattr(joblib.parallel._backend, "config", default_config)
    backend = config["backend"]
    if backend is default_config["backend"]:
        return False
    # Not `isinstance`: the backends derive from an abstract base class, and
    # an `isinstance` check with one takes a lock shared by all threads.
    return type(backend) not in _JOBLIB_THREAD_BACKENDS


_JOBLIB_THREAD_BACKENDS = (
    joblib.parallel.ThreadingBackend,
    joblib.parallel.SequentialBackend,
)


def _get_threadpool_controller():
    """Return the global threadpool controller instance."""
    global _threadpool_controller

    if _threadpool_controller is None:
        _threadpool_controller = _ThreadpoolController()

    return _threadpool_controller


def _threadpool_controller_decorator(limits=1, user_api="blas"):
    """Decorator to limit the number of threads used at the function level.

    It should be preferred over `threadpoolctl.ThreadpoolController.wrap` because this
    one only loads the shared libraries when the function is called while the latter
    loads them at import time.
    """

    def decorator(func):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            controller = _get_threadpool_controller()
            with controller.limit(limits=limits, user_api=user_api):
                return func(*args, **kwargs)

        return wrapper

    return decorator

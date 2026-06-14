import functools
import logging
import time

import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def timed(func):
    """fit/predict 시간을 함수 내부 로직과 분리해 측정."""
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        t0 = time.perf_counter()
        result = func(*args, **kwargs)
        elapsed = time.perf_counter() - t0
        logger.debug("%s completed in %.4fs", func.__qualname__, elapsed)
        return result
    return wrapper


def validate_inputs(func):
    """DataFrame 타입 + y NaN 검사를 호출부 로직과 분리."""
    @functools.wraps(func)
    def wrapper(self, X, y=None, **kwargs):
        if not isinstance(X, pd.DataFrame):
            raise TypeError("X must be a pandas DataFrame.")
        if y is not None:
            y_arr = np.asarray(y, dtype=float)
            if np.any(np.isnan(y_arr)):
                raise ValueError("y contains NaN values.")
        return func(self, X, y, **kwargs)
    return wrapper


def log_run(func):
    """루프 반복 로그를 반복 로직과 분리."""
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        logger.info("Starting %s", func.__qualname__)
        result = func(*args, **kwargs)
        logger.info("Finished %s", func.__qualname__)
        return result
    return wrapper

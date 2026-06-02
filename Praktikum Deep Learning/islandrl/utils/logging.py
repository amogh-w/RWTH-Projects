import functools
import sys
import time
from contextlib import contextmanager

from loguru import logger


def configure_logger(verbose: bool):
    """
    Configures the `loguru` logging framework's logging level.

    :param verbose: If `True`, the logging level is set to `TRACE`. Otherwise it is set to `INFO`.
    """
    configure_loguru(level="TRACE" if verbose else "INFO")


def configure_loguru(level: str = "DEBUG"):
    logger.remove(0)
    logger.add(sys.stderr, level=level, format="<green>{time:YYYY-MM-DD HH:mm:ss.SSS}</green> | "
                                               "<level>{level: <8}</level> | "
                                               "<cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - <level>{message}</level> | "
                                               "<black>{extra}</black>")


def trace(f):
    """
    A function decorator that logs the entry and exit of the function, as well as the execution time.
    :param f:
    :return:
    """

    @functools.wraps(f)
    def wrapper(*args, **kwargs):
        func_name = f.__name__

        # We kind of want to filter out the `self` argument from the list of arguments. There is no really a fool-proof
        # way to do this, so we just check if the first argument is an object or not.
        func_args = args
        if len(args) > 0 and isinstance(args[0], object):
            func_args = args[1:]

        # Logging function entry.
        with logger.contextualize(name=func_name, args=func_args, kwargs=kwargs):
            logger.trace("calling function")

            start_time = time.perf_counter()
            ret = f(*args, **kwargs)
            end_time = time.perf_counter()
            execution_time = end_time - start_time

            # Logging the execution time.
            with logger.contextualize(execution_time=execution_time):
                logger.trace("function finished")

        return ret

    return wrapper


@contextmanager
def measure(**kwargs):
    """
    A context manager that measures the execution time of the code inside the `with` block.
    :param kwargs: A set of optional key-value pairs that will be logged.
    """

    start_time = time.perf_counter()
    yield
    end_time = time.perf_counter()

    execution_time = end_time - start_time
    log("execution time", level="TRACE", execution_time=execution_time, **kwargs)


def log(msg: str, level: str = "DEBUG", **kwargs):
    """
    Logs some data using loguru. Optionally, if wandb is loaded, also logs all `kwargs` to it.
    """

    logger.log(level, msg, **kwargs)
    try:
        import wandb

        try:
            wandb.log(kwargs)
        except wandb.Error:
            # Thrown if the wandb.init() function was not called.
            pass
    except ImportError:
        # Thrown if the wandb module is not installed.
        pass

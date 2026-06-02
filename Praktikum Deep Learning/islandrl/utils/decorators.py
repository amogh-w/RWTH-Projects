import sys
from copy import deepcopy
from contextlib import contextmanager


@contextmanager
def store_and_restore_sys_argv(new_sys_argv: list[str]):
    """
    A custom context manager that temporarily changes sys.argv to new_sys_argv. In case you want to use an external
    training script like the ones provided by rl_zoo3, you can use this context manager to keep the original program
    arguments unchanged.

    Args:
        new_sys_argv (list of str): the new sys.argv to use within the context manager's scope.
    """

    # Store the original sys.argv and set them to the new ones.
    old_sys_argv = deepcopy(sys.argv)
    sys.argv = new_sys_argv

    try:
        # Executes the code within the context manager's scope (nested Python code).
        yield
    finally:
        # Restore the original sys.argv. Always gets executed, even on error.
        sys.argv = old_sys_argv

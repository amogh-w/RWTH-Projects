import os
import subprocess
import sys

from rl_zoo3.train import train as rlzoo_train

from islandrl.utils.decorators import store_and_restore_sys_argv


def train(args: list[str]):
    """
    A helper method that uses `rl_zoo3.train` to train a RL agent.

    Args:
        args (list of str): The arguments to pass to the script verbatim.
    """

    # We need to construct a command line string that invokes Python with the given set of arguments.
    # `rl_zoo3`'s train package does not provide an official API to use. Thus, we rely on a subprocess to run the
    # script.
    new_sys_argv = ["python", *args]

    # We want the original program arguments to be still available. Therefore, we use this context manager to save and
    # restore the original arguments after the training script invocation.
    with store_and_restore_sys_argv(new_sys_argv):
        print(sys.argv)
        rlzoo_train()


def render_best_video(args: list[str]):
    """
    A helper method that uses `rl_zoo3.record_video` to render a video of the best model.
    :param args: The arguments to pass to the script, verbatim.
    """
    subprocess.run(["python", "-m", "rl_zoo3.record_video", *args], env=os.environ.copy())


def plot_all(args: list[str]):
    """
    A helper method that uses `rl_zoo3.plots.plot_all` to plot the results of the training.
    :param args: The arguments to pass to the script, verbatim.
    """
    subprocess.run(["python", "-m", "rl_zoo3.plots.plot_all", *args], env=os.environ.copy())

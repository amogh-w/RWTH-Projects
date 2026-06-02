from dataclasses import dataclass

import tyro

from islandrl.cli import CommonArgs
from islandrl.utils.logging import configure_loguru
from islandrl.utils.rlzoo import train, render_best_video, plot_all


@dataclass
class Args(CommonArgs):
    pass


def main():
    # `tyro` is a library that helps you define command-line interfaces (CLIs) for your Python scripts. It is built to
    # work with Python's `dataclasses` package. The `tyro.cli` function takes a dataclass and returns an instance of the
    # class that has its values populated based on what the script has been called with.
    #
    # The CLI flags and values and derived from the dataclass field names and values.
    args = tyro.cli(Args)

    # Configures the logging framework. Has to be done after the CLI parsing to ensure the verbosity flag is available.
    configure_loguru(level="DEBUG" if args.verbose else "INFO")

    # We need to call the rl_zoo3 train function by invoking it as a script. I.e., `python -m rl_zoo3.train <args>`. We
    # construct the arguments that we pass to the said script.
    #
    # The `*(["some", "args"] if condition_is_true else [])` construct is a way to conditionally add items to a list
    # literal. The part inside the parentheses is a list literal. If the condition is true, we use the left list. If it
    # is false, we use an empty list. The `*` operator unpacks the list into individual elements.
    #
    # An alternative approach is to do the same as below, where we conditionally append items to the list by first
    # checking that the condition is true using an if-statement and then calling `append` or `extend`.
    training_args = [
        *(["--verbose", "1"] if args.verbose else []),
        "--algo",
        "a2c",
        "--env",
        args.env_id,
        "--seed",
        str(args.seed),
        "-c",
        "a2c.yaml",
        "--n-eval-envs",
        "5",
        "--eval-episodes",
        "10",
        *(["-P"] if args.progress else []),
        "--log-interval",
        "100",
    ]

    # Configure the number of environments to run in parallel.
    if args.num_envs != 5:
        training_args.extend(["-params", f"n_envs:{args.num_envs}", f"n_timesteps:{args.episodes}"])

    # Enable wandb tracking.
    if args.track:
        training_args.extend(
            ["--track", "--wandb-project-name", args.wandb_project_name]
        )

    # Enable GPU if requested.
    if args.cuda:
        training_args.extend(["--device", "cuda"])

    # This method call will execute the training script with the arguments we have constructed.
    train(training_args)

    # Render the best video if requested.
    if args.capture_video:
        video_args = [
            "--algo",
            "a2c",
            "--env",
            args.env_id,
            "-n",
            "1000",
            "--load-best",
            "-f",
            "logs",
        ]
        render_best_video(video_args)

    if args.generate_plots:
        plot_args = [
            "-a",
            "a2c",
            "--env",
            args.env_id,
            "-f",
            "logs",
            "-k",
            "ep_reward",
        ]
        plot_all(plot_args)


if __name__ == "__main__":
    main()

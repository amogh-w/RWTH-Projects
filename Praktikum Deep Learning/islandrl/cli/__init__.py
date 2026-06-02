import os
from dataclasses import dataclass
from typing import Optional

import torch


@dataclass
class CommonArgs:
    """
    A common set of CLI flags to use for experiment scripts. If you want to add your own flags for a specific
    experiment, you can inherit from this class and add your own attributes. An example is the `rl_zoo3` custom class.
    """

    exp_name: str = os.path.basename(__file__)[: -len(".py")]
    """The name of this experiment. Defaults to the filename."""

    env_id: str = "Banana-v0"
    """The Gymnasium environment ID to use for the experiment. Defaults to `Banana-v0`."""

    seed: int = 1
    """Random seed of the experiment."""

    episodes: int = 10000
    """The number of episodes to train the agent. Defaults to 10000."""

    num_envs: int = 5
    """
    The number of environments to use for training. If the value is larger than 1, environments might be vectorized.
    Defaults to 5.
    """

    batch_size: int = 16
    """The batch size for training the agent. Defaults to 16."""

    torch_deterministic: bool = True
    """If toggled, `torch.backends.cudnn.deterministic=False`, disabling deterministic CUDA algorithms."""

    cuda: bool = True
    """If toggled, CUDA will be disabled."""

    verbose: bool = False
    """If true, verbose output will be printed. Defaults to False."""

    progress: bool = True
    """If true, a progress bar or similar will be shown. Defaults to True."""

    track: bool = False
    """If toggled, this experiment will be tracked with Weights and Biases."""

    wandb_project_name: str = "ai-island"
    """The wandb's project name. Defaults to `ai-island`."""

    wandb_entity: Optional[str] = None
    """The entity (team) of wandb's project."""

    capture_video: bool = False
    """Whether to capture videos of the agent performances."""

    save_model: bool = False
    """Whether to save models during training."""

    generate_plots: bool = True
    """Whether to generate plots after training."""

    checkpoint: int = 500
    """The number of episodes between model checkpoints."""

    def as_dict(self) -> dict[str, ...]:
        """
        Returns the current CLI configuration as a dictionary.

        Notes:
            The dictionary format is implementation specific: is is not a normal Python dictionary. Depending on the
            requirements of the class extending `CommonArgs`, the dictionary might rename, add and remove keys and
            values.
        """
        raise NotImplementedError()

    def device(self) -> str:
        """
        Returns the device to use for the experiment.

        Returns:
            The device to use for the experiment.
        """

        # We use a try-except block since the `torch.cuda.is_available()` function might raise an exception if the
        # CUDA driver is not installed or if stub CUDA drivers are installed.
        try:
            return "cuda" if self.cuda and torch.cuda.is_available() else "cpu"
        except:
            return "cpu"

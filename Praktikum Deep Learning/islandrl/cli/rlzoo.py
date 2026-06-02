from dataclasses import dataclass

from islandrl.cli import CommonArgs


@dataclass
class RlZooArgs(CommonArgs):
    """
    The `rl_zoo3` training script has its own set of supported arguments. This class is meant as a mediator that maps
    our experiment script arguments to the `rl_zoo3` arguments.
    """

from dataclasses import dataclass
from typing import Literal

from islandrl.cli import CommonArgs


@dataclass
class TrlArgs(CommonArgs):
    """
    Huggingface's `trl`-based agents CLI flags.
    """

    mini_batch_size: int = CommonArgs.batch_size
    """The mini batch size to use for """

    def __post_init__(self):
        assert self.batch_size == self.mini_batch_size, \
            "The batch size and mini batch size must be the same for `trl`-based agents."

    def as_dict(self) -> dict[str, ...]:
        return {
            # Basic PPO configuration options.
            "exp_name": self.exp_name,
            "seed": self.seed,
            "batch_size": self.batch_size,
            "mini_batch_size": self.mini_batch_size,

            # `wandb` integration.
            "log_with": "wandb" if self.track else None,
            "tracker_project_name": self.wandb_project_name,
            "tracker_kwargs": {"entity": self.wandb_entity},
        }


@dataclass
class LoraArgs:
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    lora_bias: Literal["none", "all", "lora_only"] = "none"
    lora_task_type: str = "CAUSAL_LM"


@dataclass
class GenerateModelConfigArgs:
    max_new_tokens: int = 32
    do_sample: bool = True
    top_p: float = 0.6
    top_k: int = 0
    temperature: float = 0.9

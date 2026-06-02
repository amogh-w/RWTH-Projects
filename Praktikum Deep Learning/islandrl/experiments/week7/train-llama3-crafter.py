import dataclasses
from dataclasses import dataclass

import crafter
import tyro
from peft import LoraConfig
from transformers import AutoTokenizer
from trl import AutoModelForCausalLMWithValueHead

from islandrl.cli.crafter import CrafterArgs
from islandrl.cli.trl import TrlArgs, LoraArgs, GenerateModelConfigArgs
from islandrl.llm.crafter import CrafterAgent
from islandrl.utils.logging import configure_logger, log


@dataclass
class Args(TrlArgs, CrafterArgs, LoraArgs, GenerateModelConfigArgs):
    model: str = "microsoft/Phi-3-small-8k-instruct"
    video_directory: str = "videos"

    def generate_config_dict(self):
        return {
            "max_new_tokens": self.max_new_tokens,
            "do_sample": self.do_sample,
            "top_p": self.top_p,
            "top_k": self.top_k,
            "temperature": self.temperature,
        }


def main():
    args = tyro.cli(Args)
    configure_logger(args.verbose)
    log("parsed arguments", args=dataclasses.asdict(args))

    # Since we train full batches only, we need to ensure that the number of episodes is a multiple of the batch size.
    assert args.episodes % args.batch_size == 0, "Number of episodes must be a multiple of the batch size."

    device = args.device()

    # We will use LoRA to fine-tune the model. LoRA is a technique that allows us to fine-tune a model by only changing
    # weights that are relevant to a given task/input.
    lora_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias=args.lora_bias,
        task_type=args.lora_task_type,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                      "gate_proj", "up_proj", "down_proj"],
    )

    # Load the base model that we want to fine-tune.
    model_kwargs = {
        "device_map": "auto",
        "peft_config": lora_config,
        "trust_remote_code": True,
    }
    model = AutoModelForCausalLMWithValueHead.from_pretrained(args.model, **model_kwargs).to(device)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    log(f"loaded model and tokenizer")

    # Loads the agent and optionally captures a video of the agent playing the game.
    agent = CrafterAgent(model=model, tokenizer=tokenizer, device=device)
    env = crafter.Env(seed=args.seed)
    if args.capture_video:
        env = crafter.Recorder(
            env, args.video_directory,
            save_stats=True,
            save_episode=False,
            save_video=args.capture_video,
        )
    log("created crafter environment")

    # The training loop.
    for episode in range(args.episodes):
        log("training episode", episode=episode)

        observation, info = env.reset()
        done = False

        while not done:
            action = agent.act(observation)
            observation, reward, terminated, info = env.step(action)
            agent.assign_reward(reward)
            done = terminated

        # We want to ensure that we played enough episodes to train a full batch with the PPO trainer.
        # If `should_train` is false, then `terminate_episodes` short-circuits and simply appends data
        # to lists.
        should_train = (episode + 1) % args.batch_size == 0
        training_stats = agent.terminate_episode(should_train=should_train)


if __name__ == "__main__":
    main()

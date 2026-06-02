"""
Trains llama3 against the crafter environment.
"""

import os
# os.environ["CUDA_VISIBLE_DEVICES"] = "0,1"
# os.environ["WORLD_SIZE"] = "1"

# import sys
# sys.path.append(os.path.join(os.path.dirname(__file__), "../../../crafter"))
# sys.path.append(os.path.join(os.path.dirname(__file__), "../../.."))
# print(sys.path)

import dataclasses
from dataclasses import dataclass

import crafter
import torch
import tyro
from peft import LoraConfig
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig, HfArgumentParser
from trl import AutoModelForCausalLMWithValueHead

from accelerate import Accelerator
from islandrl.cli.crafter import CrafterArgs
from islandrl.cli.trl import PPOConfigArgs, TrlArgs, LoraArgs, GenerateModelConfigArgs
from islandrl.llm.crafter import CrafterAgent, CrafterLlamaAgent
from islandrl.utils.logging import configure_logger, log

from trl import (
    PPOTrainer,
    PPOConfig,
    create_reference_model,
)


@dataclass
class Args(TrlArgs, CrafterArgs, LoraArgs, GenerateModelConfigArgs, PPOConfigArgs):
    # model: str = "meta-llama/Meta-Llama-3-8B-Instruct"
    model: str = "meta-llama/Llama-2-7b-chat-hf"
    video_directory: str = "videos"
    
    def ppo_config_dict(self) -> dict[str, ...]:
        root = super().ppo_config_dict()
        return root | {
            "exp_name": self.exp_name,
            "log_with": "wandb" if self.track else None,
            "task_name": "train",
            "tracker_kwargs": {
                "wandb": { "entity": self.wandb_entity, "name": self.wandb_project_name }
            } if self.track else {},
        }


def main():
    parser = HfArgumentParser(Args)
    args: Args = parser.parse_args_into_dataclasses()[0]
    # args: Args = tyro.cli(Args)
    configure_logger(args.verbose)
    log("parsed arguments", args=dataclasses.asdict(args))
    
    # Initialize `wandb`.
    if args.track:
        from islandrl.utils.wandb import init_wandb

        log("initializing wandb")
        init_wandb(
            entity=args.wandb_entity,
            project=args.wandb_project_name,
            experiment=args.exp_name,
            job_type="train",
            config=dataclasses.asdict(args),
        )
    
    # Since we train full batches only, we need to ensure that the number of episodes is a multiple of the batch size.
    # assert args.episodes % args.batch_size == 0, "Number of episodes must be a multiple of the batch size."

    device = args.device()
    log(f"running on {device}")

    # We want to quantize our model to reduce its memory usage.
    quantization_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_storage=torch.bfloat16,
    )

    # We will use LoRA to fine-tune the model. LoRA is a technique that allows us to fine-tune a model by only changing
    # weights that are relevant to a given task/input.
    lora_config = LoraConfig(
        **args.lora_config_dict(),
        # target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
        #              "gate_proj", "up_proj", "down_proj"],
    )
    print(lora_config)

    # Load the base model that we want to fine-tune.
    model_kwargs = {
        # "device_map": "cuda",
        "peft_config": lora_config,
        "torch_dtype": torch.bfloat16,
        "trust_remote_code": True,
        "attn_implementation": "flash_attention_2",
    }
    
    current_device = Accelerator().local_process_index
    model = AutoModelForCausalLMWithValueHead.from_pretrained(
        args.model,
        torch_dtype=torch.bfloat16,
        quantization_config=quantization_config,
        peft_config=lora_config,
        device_map={"": current_device},
        # **model_kwargs
    )
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)

    # Apparently the phi3 model variations `small` and `mini` have different kinds of tokens defined.
    # The original `small` model I tried did not work as expected, because their was no `unk` token available. The provided
    # example code from huggingface thus failed due to misaligned vector sizes.
    #
    # This part has to be changed for every single model that one wants to use. There is sadly no universal way
    # to handle this, reducing the (originally intended) reusability of this training code significantly.
    # tokenizer.pad_token = tokenizer.eos_token
    
    tokenizer.add_special_tokens({"pad_token": "<pad>"})
    model.pretrained_model.resize_token_embeddings(len(tokenizer))
    
    # This is the "recommended" token configuration for training phi3 as provided by Microsoft. However, this does
    # only work for the `mini`+ models (see above why).
    #
    # tokenizer.model_max_length = 2048
    # tokenizer.pad_token = tokenizer.unk_token  # use unk rather than eos token to prevent endless generation
    # tokenizer.pad_token_id = tokenizer.convert_tokens_to_ids(tokenizer.pad_token)
    # tokenizer.padding_side = 'right'

    log(f"loaded model and tokenizer")

    # Loads the agent and optionally captures a video of the agent playing the game.
    # agent = CrafterLlamaAgent(model=model, tokenizer=tokenizer, device=device, ppo_config_dict=args.ppo_config_dict(), generate_config_dict=args.generate_config_dict(), lora_config=lora_config)
    agent = CrafterLlamaAgent(model=model, tokenizer=tokenizer, device=device)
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

        observation = env.reset()
        done = False

        step = 0
        while not done:
            action = agent.act(observation)

            log("applying action to environment", action=action, episode=episode, step_=step)
            observation, reward, terminated, info = env.step(action)
            agent.assign_reward(reward)
            done = terminated
            step += 1
            if step == 5:
                break
        
        episode_stats = {
            "episode": episode,
            "total_return": sum(agent.current_episode_rewards),
            "message_count": len(agent.current_episode_messages),
            "episode_messages": agent.current_episode_messages,
        }
        training_stats = agent.terminate_episode()
        episode_stats.update(training_stats)
        log("episode stats", level = "DEBUG", **episode_stats)
        
        if args.checkpoint and episode != 0 and episode % args.checkpoint == 0:
            agent.create_checkpoint(episode)


if __name__ == "__main__":
    main()

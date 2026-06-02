"""
Trains llama2 against crafter to check if our training code is the issue or the underlying
model is the issue. Does disable message history. Not used in the final submission. 
"""
import os

from islandrl.cli import CommonArgs
os.environ["CUDA_VISIBLE_DEVICES"] = "0,1"
os.environ["WORLD_SIZE"] = "1"

import json
import random
import tyro

import regex
from islandrl.llm.llamagym import LLama2GymAgent
import wandb
import crafter
from transformers import AutoTokenizer
from peft import LoraConfig
from trl import AutoModelForCausalLMWithValueHead

from tqdm import trange
import wandb
import gym


action_mappings = {
    "move": {
        "left": 1,
        "right": 2,
        "up": 4,
        "down": 3
    },
    "eat": 5,
    "drink": 5,
    "sleep": 6
}


class Agent(LLama2GymAgent):
    def __init__(self, model, tokenizer, device, generate_config_dict=None, ppo_config_dict=None, track: bool = False):
        super().__init__(model, tokenizer, device, generate_config_dict, ppo_config_dict)
        self._track = track
    
    def get_system_prompt(self) -> str:
        return """You are in a game and want to make always water level, food level, energy level full. You can die if you hunger, thirsty, low energy, food/energy/water value of 9 means you're full, 0 means you are about to die. Try to make everything 9 out of 9. You have no benefit if for example food/water value is 9 and you eat/drink. You can eat/drink the food/water if you are at pos for example [x,y] and the food/water at [x+1,y] or [x-1,y] or [x,y-1] or [x,y+1]. Go to the position of the water/food. So you have to be one step away of it and then eat or drink. So get as close as possible. You can increase your energy if you sleep. You must supply your responses in the form of valid JSON objects. Your responses will specify which of the following actions you intend to take:
    
        * Move (direction: "up", "down", "left", "right") [x,y] x for right/left, y for up/down
        * Eat (if you are one position next to the food)
        * Drink
        * Sleep
        
        Example: If you are at position [2,3] and want to move left, you will be at [1,3]. If you move right, you are at [3,3]. If you move up, you are at [2,4] and if you move down you are at [2,2].
        Here is an example of a valid response, but also explain shortly your decision and prefer multiple actions directly:
        {
            "action": [
                {
                    "type": "move",
                    "direction": "right"
                },
                {
                    "type": "eat"
                },
                {
                    "type": "drink"
                },
                {
                    "type": "sleep"
                }
            ]
        }.
        
        Do not drink if your water level is 9 out of 9. Do not eat or sleep aswell if it is 9 out of 9. But if it is below 9, do drink or eat. So for example, if your water level is 9. Do not drink and rather explore the environment.
        
        In generally if you can not find anything. Go in a certain direction for a long time, for example:
        
        {
            "action": [
                {
                    "type": "move",
                    "direction": "left"
                },
                {
                    "type": "move",
                    "direction": "left"
                },
                {
                    "type": "move",
                    "direction": "left"
                },
                {
                    "type": "move",
                    "direction": "left"
                },
                {
                    "type": "move",
                    "direction": "left"
                },
                {
                    "type": "move",
                    "direction": "left"
                }
            ]
        } If your position does not change, try an another direction."""

    def format_observation(self, observation, info) -> str:
        hunger, thirst, energy = info['food'], info['water'], info['energy']
        
        player_pos = list(info['player_pos'])
        cow_pos: list[tuple[int, int]] = info['cow_pos']
        water_pos: list[tuple[int, int]] = info['water_pos']
        closest_water = min(water_pos, key=lambda pos: abs(player_pos[0] - pos[0]) + abs(player_pos[1] - pos[1])) if water_pos else None
        
        if cow_pos and water_pos:
            description = f"You are on position {player_pos}. FOOD is on positions {cow_pos[0].tolist()}. WATER is on positions {closest_water}. Your food level is {hunger} out of 9. Your water level is {thirst} out of 9. Your energy level is {energy} out of 9."
        elif cow_pos:
            description = f"You are on position {player_pos}. Food is on positions {cow_pos[0].tolist()}. No water detected. Your food level is {hunger} out of 9. Your water level is {thirst} out of 9. Your energy level is {energy} out of 9."
        elif water_pos:
            description = f"You are on position {player_pos}. No food detected. Water is on positions {closest_water}. Your food level is {hunger} out of 9. Your water level is {thirst} out of 9. Your energy level is {energy} out of 9."
        else:
            description = f"You are on position {player_pos}. No food detected. No water detected. Your food status is {hunger} out of 9. Your water level is {thirst} out of 9. Your energy level is {energy} out of 9."
        return description

    def init_episode(self, episode: int):
        self._episode = episode

    def extract_action(self, response: str):
        try:
          print(f"\n\n>>>> RESPONSE:\n{response}\n\n")
          message = extract_json(response)
          action = message.get("action", [{}])
          
          mapped_actions = []
          for action in action:
              action_type = action.get("type", "")
              if action_type == "move":
                  # Getting direction
                  move_direction = action.get("direction", "")
                  mapped_actions.append(action_mappings["move"].get(move_direction, 0))
              elif action_type in ["eat", "drink", "sleep"]:
                  mapped_actions.append(action_mappings[action_type])
              else:
                  # if no action known
                  mapped_actions.append(0)
          
          self._cached_actions = mapped_actions
          return self._cached_actions.pop(0) - 1
        except Exception as e:
          print(e)
        
        # In case no action could be extraced, return a random action.
        if self._track:
            wandb.log({"episode": self._episode, "random_step": True})
        return random.randint(0,3)

JSON_REGEX = regex.compile(r'\{\{?(?:[^{}]|(?R))*\}\}?', regex.DOTALL)
def extract_json(response: str):
      def replace_double_curly_with_curly(s: str) -> str:
        return s.replace('{{', '{').replace('}}', '}')
      
      # Basic cleanup.
      response = response.strip()

      # If the string ends in curly braces, we assume valid JSON.
      if response.startswith('{') and response.endswith('}'):
        return json.loads(replace_double_curly_with_curly(response))
      
      # Else we want to find the first occurrance of JSON.
      match = JSON_REGEX.search(response)
      if match:
          json_str = match.group(0)
          try:
              print(json_str)
              print(type(json_str))
              parsed_json = json.loads(replace_double_curly_with_curly(json_str))
              print("parsed")
              return parsed_json
          except json.JSONDecodeError as e:
              print(e)
              print("decode error")
              return None

      print("default none")
      return None


class Args(CommonArgs):
    pass


if __name__ == "__main__":
    args = tyro.cli(Args)
    
    hyperparams = {
        "model_name": "meta-llama/Llama-2-7b-chat-hf",
        "env": "CrafterReward-v1",
        "lora/r": 16,
        "lora/lora_alpha": 32,
        "lora/lora_dropout": 0.05,
        "lora/bias": "none",
        "lora/task_type": "CAUSAL_LM",
        "load_in_8bit": True,
        "batch_size": 8,
        "seed": 42069,
        "episodes": 5000,
        "generate/max_new_tokens": 2048,
        "generate/do_sample": True,
        "generate/top_p": 0.6,
        "generate/top_k": 2,
        "generate/temperature": 0.1,
    }

    if args.track:
        wandb.init(project=os.environ.get("WANDB_PROJECT"), config=hyperparams)
    
    device = "cuda:0"
    HF_TOKEN = os.environ.get("HF_TOKEN")

    lora_config = LoraConfig(
        **{
            key.split("/")[-1]: value
            for key, value in hyperparams.items()
            if key.startswith("lora/")
        }
    )
    model = AutoModelForCausalLMWithValueHead.from_pretrained(
        pretrained_model_name_or_path=hyperparams["model_name"],
        peft_config=lora_config,
        load_in_4bit=hyperparams["load_in_8bit"],
        token=HF_TOKEN,
    ).to(device)
    tokenizer = AutoTokenizer.from_pretrained(hyperparams["model_name"], token=HF_TOKEN)
    tokenizer.add_special_tokens({"pad_token": "<pad>"})
    model.pretrained_model.resize_token_embeddings(len(tokenizer))

    agent = Agent(
        model,
        tokenizer,
        device,
        {
            key: value
            for key, value in hyperparams.items()
            if key.startswith("generate/")
        },
        {
            "batch_size": hyperparams["batch_size"],
            "mini_batch_size": hyperparams["batch_size"],
        },
        track=args.track,
    )
    
    # We skip the `gym` initialization and directly use crafter, since there exist a lot of incompatibilities 
    # that are impossible to deal with due to gym/gymnasium version mismatches and yanked versions.
    env = crafter.Env()
    # env = crafter.Recorder(
    #     env, args.outdir,
    #     save_stats=True,
    #     save_episode=False,
    #     save_video=False,
    # )

    for episode in trange(hyperparams["episodes"]):
        observation, info = env.reset()
        done = False
        agent.init_episode(episode)

        while not done:
            action = agent.act(observation, info)
            
            if args.track:
                wandb.log({"action": action})
            
            observation, reward, terminated, info = env.step(action)
            agent.assign_reward(reward)
            done = terminated

        episode_stats = {
            "episode": episode,
            "total_return": sum(agent.current_episode_rewards),
            "message_ct": len(agent.current_episode_messages),
            "episode_messages": agent.current_episode_messages,
        }
        train_stats = agent.terminate_episode()
        episode_stats.update(train_stats)
        
        if args.track:
            wandb.log(episode_stats)

        # Store the model every 250 episodes
        if episode % 0 == 0 and episode >= 0:
            agent.save(f"{episode}")

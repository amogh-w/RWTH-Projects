import gymnasium as gym
import tyro
from trl import AutoModelForCausalLMWithValueHead
from transformers import AutoTokenizer

import numpy as np

from transformers import PreTrainedModel

from islandrl.cli.banana import BananaArgs
from islandrl.env.banana import LEFT, UP, RIGHT, DOWN, index_to_coord
from islandrl.llm.learning_agent import Agent
from islandrl.cli.trl import TrlArgs

action_name_to_id_dict = {
    "left": LEFT,
    "right": RIGHT,
    "up": UP,
    "down": DOWN,
}


class Args(TrlArgs, BananaArgs):
    """Experiment CLI arguments."""

    model: str = "microsoft/phi-2"
    """The Huggingface model to use for the experiment. Defaults to 'microsoft/phi-2'."""


class BananaAgent(Agent):
    def __init__(self, model: PreTrainedModel, tokenizer, device: str, ppo_config: dict = None):
        super().__init__(model=model, tokenizer=tokenizer, device=device, ppo_config_dict=ppo_config)

    def extract_action(self, response: str) -> gym.core.ActType:
        is_valid = any(s == response for s in ["left", "right", "up", "down"])
        if not is_valid:
            return None
        return action_name_to_id_dict[response]

    def format_observation(self, observation: gym.core.ObsType) -> str:
        # Reconstruct the board from the observation state (index of player and banana inside flattened list).
        board = np.full(shape=(5, 5), fill_value="•")
        board[index_to_coord(observation[0], SIZE)] = "P"
        board[index_to_coord(observation[1], SIZE)] = "B"
        print(board)
        return "\n".join(["".join(row) for row in board])

    def get_system_prompt(self) -> str:
        return """
        You are a playing a video game on a 5x5 grid world. Your goal is to reach the location of a banana.
        Each step, you will get the state of the board drawn as a 5x5 grid with the following symbols:
        
        - 'P' represents the player
        - 'B' represents the banana
        - '•' represents an empty cell.
        
        You can move in four directions: up, down, left, and right. When you make a decision, only respond with the
        direction you want to move to in lowercase. You are only allowed to respond with a single action.
        Moving out of the grid will terminate the game. You will receive a reward once you reach the banana.
        The game ends then.
        
        The next section contains some examples. First you will see the input, followed by a newline, and then the 
        action you can take.
        
        P••••
        •••••
        •••••
        •••••
        ••••B
        right
        
        •P•••
        •••••
        •••••
        •••••
        ••••B
        down
        
        •••••
        •P•••
        •••••
        •••••
        ••••B
        down
        
        •••••
        •••••
        •P•••
        •••••
        ••••B
        
        The following contains actions you should not take. Either due to running out of bounds, or due to going
        further away from the banana.
        
        •••••
        •••••
        •P•••
        •••••
        ••••B
        left
        
        •••••
        •••••
        •P•••
        •••••
        ••••B
        up
        
        •••••
        •••••
        •••••
        •••••
        •••PB
        left
        
        •••••
        •••••
        •••••
        •••••
        •••PB
        down
        """.strip()


# Global variables for the game size.
# TODO: is there a cleaner way to handle this?
SIZE: int


def main():
    global SIZE

    args = tyro.cli(Args)
    SIZE = args.size

    # Load and set up the LLM.
    device = args.device()
    model = AutoModelForCausalLMWithValueHead.from_pretrained(args.model, torch_dtype="auto",
                                                              trust_remote_code=True).to(device)
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)

    # We need to construct the PPO configuration to enable custom features like statistics tracking via `wandb`.
    agent = BananaAgent(model=model, tokenizer=tokenizer, device=device, ppo_config=args.as_dict())
    env = gym.make(args.env_id, size=SIZE)

    # The training loop.
    for episode in range(args.episodes):
        # We start with a fresh environment.
        observation, info = env.reset()
        done = False

        # We want to play the game as long as the agent has not reached the banana. Since banana also supports
        # truncation (running out-of-bounds), we need to check for that as well.
        while not done:
            action = agent.act(observation)  # act based on observation
            observation, reward, terminated, truncated, info = env.step(action)
            agent.assign_reward(reward)  # provide reward to agent
            done = terminated or truncated

        train_stats = agent.terminate_episode()  # trains the LLM if batch is full


if __name__ == "__main__":
    main()

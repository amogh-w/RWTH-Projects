"""
Description: Runs several episodes of the crafter environment with a given policy for given steps each episode to 
    create csv file that contain all relevant stats for evaluation
"""

from abc import ABC, abstractmethod

from ..run_LLM_eval import Llama3Agent
import gym
import crafter
import pygame
import json

import os
import argparse
import csv

import numpy as np
import imageio

from stable_baselines3 import PPO

# ============================================== AGENT CLASSES ============================================== #

class Agent(ABC):
    def __init__(self, action_space):
        """Custom init code like model loading, LLM loading, ..."""
        self.action_space = action_space

    @abstractmethod
    # gym does not have ObsType and ActionType  -  maybe gymnasium has
    def observe_environment_and_take_action(self, observation) -> int:
        """This is implemented by each agent to make it easier to call and work with them."""
        pass

# WITH ZOMBIES
class PPOAgent(Agent):
    def __init__(self, action_space):
        self.model = PPO.load("PPO-Z-20A-0.25clip-128batch-1e-4-0.995gamma-0.95gae-0.01ent-0.5vf-steps")
    def observe_environment_and_take_action(self, observation) -> int:
        action, _states = self.model.predict(observation, deterministic=False)
        return action
    
class PPO_originalAgent(Agent):
    def __init__(self, action_space):
        self.model = PPO.load("PPO-64x64-20ActE-1D.zip")
    def observe_environment_and_take_action(self, observation) -> int:
        action, _states = self.model.predict(observation, deterministic=False)
        return action
    
class RandomAgent(Agent):
    """
    Random policy
    """
    def __init__(self, action_space):
        super().__init__(action_space)

    def observe_environment_and_take_action(self, observation) -> int:
        return self.action_space.sample()
    
class MoveUpAgent(Agent):
    """
    For testing purposes.
    Policy that always moves up
    """
    def __init__(self, action_space):
        super().__init__(action_space)

    def observe_environment_and_take_action(self, observation) -> int:
        move_up_index = 2 # action index in data.yaml (if noop is deactivated)
        return move_up_index
    
class MoveDownAgent(Agent):
    """
    For testing purposes.
    Policy that always moves down
    """
    def __init__(self, action_space):
        super().__init__(action_space)

    def observe_environment_and_take_action(self, observation) -> int:
        move_up_index = 3 # action index in data.yaml (if noop is deactivated)
        return move_up_index
    
class MoveLeftAgent(Agent):
    """
    For testing purposes.
    Policy that always moves left
    """
    def __init__(self, action_space):
        super().__init__(action_space)

    def observe_environment_and_take_action(self, observation) -> int:
        move_up_index = 0 # action index in data.yaml (if noop is deactivated)
        return move_up_index

class MoveRightAgent(Agent):
    """
    For testing purposes.
    Policy that always moves right
    """
    def __init__(self, action_space):
        super().__init__(action_space)

    def observe_environment_and_take_action(self, observation) -> int:
        move_up_index = 1 # action index in data.yaml (if noop is deactivated)
        return move_up_index
    
# ============================================== CLI ARGUMENTS ============================================== #

# Define arguments
parser = argparse.ArgumentParser()
parser.add_argument('--model_type', default='Random', help='Type of model like: Llama3, Phi3, PPO, A2C. You can also add a version like: A2C_week8.')
parser.add_argument('--model_path', default='', help='Path to model. Leave empty for random policy')
parser.add_argument('--outdir', default='examples/evaluation/logdir/random')
parser.add_argument('--steps', type=int, default=100000, help='Number of max. steps in every episode.')
parser.add_argument('--episodes', type=int, default=5, help='Number of episodes')
parser.add_argument('--seed', type=int, default=None, help='Run all episodes with the same seed (aka terrain). \
                    Default is a random seed for every episode. If create_heatmap is activated the same random seed will be set for all episodes.')
# render every episodes one after another
parser.add_argument('--render', action='store_true', help='Render the environment.')
parser.add_argument('--fps', type=int, default=25, help='Frames per second for rendering.')
# arguments to activate heatmap data & corresponding terrain-map
parser.add_argument('--create_heatmap', dest='create_heatmap', action='store_true', help='Per default True. Used to track the agent positions (as average of all episodes) for a fixed map-seed.')
args = parser.parse_args()

# ======================== RUN ENVIRONMENT  &  CREATE CSV WITH EVAL. STATS  &  CREATE HEAT MAP ======================== #

# Replace with your custom agent, e.g., Llama3Agent, Phi3Agent, PPOAgent, A2CAgent etc.

# Get the type of the policy without additional information
model_type = args.model_type.lower().split('_')[0]
if model_type == 'random':
    AGENT = RandomAgent
elif model_type == 'move_up': # for testing purpose
    AGENT = MoveUpAgent
elif model_type == 'move_down': # for testing purpose
    AGENT = MoveDownAgent
elif model_type == 'move_left': # for testing purpose
    AGENT = MoveLeftAgent
elif model_type == 'move_right': # for testing purpose
    AGENT = MoveRightAgent
elif model_type == 'llama3':
    AGENT = Llama3Agent
else:
    # TODO: divide for type of agent - or better in Agent constructor ?
    # AGENT = Llama3Agent
    AGENT = PPOAgent


def main():

    heatmap_seed = None

    # Save the terrain map for the 1 fixed seed  &  Preparations to track agent positions 
    if args.create_heatmap:
        # create one fixed seed for all episodes
        heatmap_seed = np.random.randint(0, 2**31 - 1) if args.seed is None else args.seed

        # Create the output directory for the terrain map if it doesn't exist
        terrain_dir = 'examples/evaluation/map_of_terrain'
        os.makedirs(terrain_dir, exist_ok=True)
        png_file_terrain = os.path.join(terrain_dir, f'seed_{heatmap_seed}.png')

        # Save a map of the whole terrain
        env = crafter.Env(area=(64,64), view=(64,64), size=1024, seed=heatmap_seed)
        image = env.reset(create_map=True)
        imageio.imsave(png_file_terrain, image)
        print(f'Saved terrain map: {png_file_terrain}')

        agent_pos = np.zeros((64, 64))
        # Create the output directory for heatmap data if it doesn't exist
        agent_pos_dir = 'examples/evaluation/heatmap_data'
        os.makedirs(agent_pos_dir, exist_ok=True)
        csv_file_heatmap = os.path.join(agent_pos_dir, f'{args.model_type}_{heatmap_seed}.csv')


    # Create the output directory for stats if it doesn't exist
    output_dir = 'examples/evaluation/evaluation_stats'
    os.makedirs(output_dir, exist_ok=True)
    heatmap_suffix = f'_{heatmap_seed}' if heatmap_seed is not None else ''
    csv_file_stats = os.path.join(output_dir, f'{args.model_type}{heatmap_suffix}.csv')


    # Open the CSV file for writing
    with open(csv_file_stats, mode='w', newline='') as file:
        writer = csv.writer(file)
        # Write the csv header
        writer.writerow(['Model-Type', 'Episode', 'Steps Survived', 'Reward', 'Death by low food', 'Death by low water', 'Death by low energy'])

        for episode in range(1, args.episodes + 1):
            print(f">>>>>>>>>>>>>>>>>>>>>>>> Episode: {episode}")
            
            # Initialize a new crafter environment
            env = crafter.Env(seed = heatmap_seed)
            env = crafter.Recorder(
                env, args.outdir,
                save_stats=True,
                save_episode=False,
                save_video=False,
            )

            # print(f'Action space: {env.action_space}')
            agent = AGENT(env.action_space)
            obs, info = env.reset()
            done = False
            step_count = 0
            accumulated_reward = 0
            step = 0 

            # Init pygame to render episode
            if args.render:
                pygame.init()
                screen = pygame.display.set_mode((600, 600))
                clock = pygame.time.Clock()

            # run episode until agent dies
            while not done and step < args.steps:
                action = agent.observe_environment_and_take_action(obs, info)
                obs, reward, done, info = env.step(action)

                accumulated_reward += reward
                step += 1
                step_count += 1

                # Render episode
                if args.render:
                    image = env.render(size = (600, 600))
                    surface = pygame.surfarray.make_surface(image.transpose((1, 0, 2)))
                    screen.blit(surface, (0, 0))
                    pygame.display.flip()
                    clock.tick(args.fps)

            # Write the episode data to the CSV file
            writer.writerow([
                args.model_type, 
                episode, 
                step_count, 
                round(accumulated_reward, 2),
                info['dead_info']['food'] == 0,
                info['dead_info']['water'] == 0,
                info['dead_info']['energy'] == 0,
            ])
            print(f"Saved evaluation stats of episode {episode}/{args.episodes} and seed: {env._seed} to {csv_file_stats}")

            # track agent positions during episode
            if args.create_heatmap:
                agent_pos += info['locations']


    # Save the average of the agent positions during all episodes
    if args.create_heatmap:
        # calculate average over all episodes
        agent_pos /= args.episodes

        np.savetxt(csv_file_heatmap, agent_pos, delimiter=',')

if __name__ == '__main__':
    main()
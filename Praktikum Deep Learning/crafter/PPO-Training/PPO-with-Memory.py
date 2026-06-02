import argparse
import crafter
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
import torch
import gym
import numpy as np
import torch.nn as nn
from collections import deque
from gym import spaces
import json


# Parser for Arguments
parser = argparse.ArgumentParser()
parser.add_argument('--outdir', default='logdir/crafter_reward-ppo/Multiple-states')
parser.add_argument('--steps', type=float, default=22538736) # 2046*16*459 (306 for 1e7)
parser.add_argument('--model_save_path', default='ppo_crafter_model')
args = parser.parse_args()

#################### CLASS FOR UPDATING CRAFTER ENV AND GETTING PREVIOUS STATES##############################
# class HistoryWrapper(gym.Env):
#     def __init__(self, env, history_length=1):
#         self.env = env
#         self.history_length = history_length # number of previous states we want to consider
#         self.state_history = deque([], maxlen=history_length) # To store state history 
        
#         # Original dimensions
#         num_planes, height, width = 3, 10, 7
        
#         # New observation space
#         low = np.zeros((history_length, num_planes, height, width), dtype=np.float32)
#         high = np.ones((history_length, num_planes, height, width), dtype=np.float32)
        
#         self.observation_space = spaces.Box(low=low, high=high, dtype=np.float32)
        
#         # Action space not changed
#         self.action_space = env.action_space

#     def reset(self):
#         initial_state = self.env.reset()
#         for _ in range(self.history_length):
#             self.state_history.append(initial_state)
#         return np.array(self.state_history)

#     def step(self, action):
#         next_state, reward, done, info = self.env.step(action)
#         self.state_history.append(next_state)
#    #     print("Start")
#    #     print(self.state_history)
#         return np.array(self.state_history), reward, done, info
 
#################### CLASS FOR UPDATING CRAFTER ENV AND GETTING PREVIOUS STATES##############################
class HistoryWrapper(gym.Env):
    def __init__(self, env, history_length=10):
        self.env = env
        self.history_length = history_length  # number of previous states we want to consider
        self.state_history = deque([], maxlen=history_length)  # To store state history 
        
        num_features = 257  # Total number of features in a flattened state

        # New observation space for history of states
        low = np.zeros((history_length, num_features), dtype=np.float32)  # All elements initialized to 0
        high = np.ones((history_length, num_features), dtype=np.float32)  # All elements initialized to 1
        
        self.observation_space = spaces.Box(low=low, high=high, dtype=np.float32)

        # Action space not changed
        self.action_space = env.action_space

    def reset(self):
        initial_state = self.env.reset()
        for _ in range(self.history_length):
            self.state_history.append(initial_state)
        return np.array(self.state_history)

    def step(self, action):
        next_state, reward, done, info = self.env.step(action)
        self.state_history.append(next_state)
        return np.array(self.state_history), reward, done, info
    

class StateActionHistoryWrapper(gym.Env):
    def __init__(self, env, history_length=20):
        self.env = env
        self.history_length = history_length  # Number of previous actions we want to consider
        self.num_actions = 6
        
        num_features = 257  # Total number of features in a flattened state
        total_features = num_features + (history_length * self.num_actions) + (history_length * 3)  # add reaq features
        
        self.observation_space = spaces.Box(low=0, high=1, shape=(total_features,), dtype=np.float32)
        
        # Initialize action history with zero-vectors
        self.action_history = deque([np.zeros(self.num_actions) for _ in range(history_length)], maxlen=history_length)
        # Initialize reaq history with zero-vectors
        self.reaq_history = deque([np.zeros(3) for _ in range(history_length)], maxlen=history_length)
        
        self.action_space = env.action_space

    def reset(self):
        self.action_history.clear()
        self.reaq_history.clear()
        self.action_history.extend([np.zeros(self.num_actions) for _ in range(self.history_length)])
        self.reaq_history.extend([np.zeros(3) for _ in range(self.history_length)])
        
        initial_state = self.env.reset().flatten()
        state_with_histories = np.concatenate([
            initial_state,
            np.concatenate([action for action in self.action_history]),
            np.concatenate([reaq for reaq in self.reaq_history])
        ])
        return state_with_histories

    def step(self, action):
        next_state, reward, done, info = self.env.step(action)
        next_state_flat = next_state.flatten()

        # action one-hot encoded
        action_one_hot = np.zeros(self.num_actions)
        action_one_hot[action] = 1
        self.action_history.append(action_one_hot)

        # process info['reaq'] and convert to one-hot
        reaq_value = info.get('reaq', 0)
        reaq_one_hot = np.zeros(3)
        reaq_one_hot[reaq_value] = 1
        self.reaq_history.append(reaq_one_hot)

        # Concatenate state with action and reaq histories
        state_with_histories = np.concatenate([
            next_state_flat,
            np.concatenate([action for action in self.action_history]),
            np.concatenate([reaq for reaq in self.reaq_history])
        ])
        return state_with_histories, reward, done, info


# Function to create a new instance of Crafter environment
def create_custom_crafter_env():
    env = crafter.Env()   # Crafter Env
    #env = HistoryWrapper(env) # Changing crafter for getting past states
    env = StateActionHistoryWrapper(env)
    return env

# Reeducing learning rate over time
def linear_schedule(initial_value):
    def func(progress_remaining):
        return progress_remaining * initial_value
    return func

# Changing Network structure
policy_kwargs = dict(
    activation_fn=torch.nn.ReLU,
    net_arch={'pi': [64, 64], 'vf': [64, 64]}
)

# # Creating Environment
# env = crafter.Env()
# # env = crafter.Recorder(
# #     env, args.outdir,
# #     save_stats=True,
# #     save_episode=False,
# #     save_video=False,
# # )

# # Changing crafter for getting past states
# env = HistoryWrapper(env)

# For parallel computation
num_envs = 16
env = make_vec_env(env_id=create_custom_crafter_env, n_envs=num_envs, seed = 2024)

# Testing if Cuda is Avalaible
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device : {device}")


# Define hyperparameters as a dictionary
hyperparameters = {
    'total_timesteps': args.steps,
    'learning_rate': 3e-4,
    'batch_size': 64,
    'gamma': 0.99,
    'clip_range' : 0.2,
    'gae_lambda': 0.95,
    'ent_coef': 0.01,
    'vf_coef': 0.5,
    'max_grad_norm': 0.5,
    'clip_range_vf': None,
}

# Initialize the PPO model with hyperparameters
model = PPO('MlpPolicy', env, verbose=1, policy_kwargs=policy_kwargs,
            learning_rate=hyperparameters['learning_rate'],
            batch_size=hyperparameters['batch_size'],
            gamma=hyperparameters['gamma'],
            clip_range=hyperparameters['clip_range'],
            gae_lambda = hyperparameters['gae_lambda'],
            ent_coef=hyperparameters['ent_coef'],
            vf_coef=hyperparameters['vf_coef'],
            max_grad_norm=hyperparameters['max_grad_norm'],
            clip_range_vf=hyperparameters['clip_range_vf'],
            device="cuda",
            seed = 2024)

# Save to a JSON file
with open('hypp.json', 'w') as f:
    json.dump(hyperparameters, f, indent=4)
    
model.learn(total_timesteps=args.steps)
model.save("PPO-Z-20A")
env.close()

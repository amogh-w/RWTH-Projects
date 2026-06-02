import argparse
import crafter
import stable_baselines3
from stable_baselines3 import A2C
from stable_baselines3 import PPO
import torch
import gym
import numpy as np
import torch.nn as nn
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor

class CustomLSTMPolicy(BaseFeaturesExtractor):
    def __init__(self, observation_space, features_dim):
        super(CustomLSTMPolicy, self).__init__(observation_space, features_dim)

        # Define your LSTM architecture
        self.lstm = nn.LSTM(input_size=observation_space.shape[0], hidden_size=features_dim, batch_first=True)

    def forward(self, observations):
        # Assume observations shape (batch, time, features)
        lstm_out, _ = self.lstm(observations)
        return lstm_out[:, -1, :]  # Return only the last output from sequence


# Parser for Arguments
parser = argparse.ArgumentParser()
parser.add_argument('--outdir', default='logdir/crafter_reward-ppo/09.channels3-wB.A2C2')
parser.add_argument('--steps', type=float, default=1e7) 
parser.add_argument('--model_save_path', default='ppo_crafter_model')
args = parser.parse_args()


# Creating Environment
env = crafter.Env()
env = crafter.Recorder(
    env, args.outdir,
    save_stats=True,
    save_episode=False,
    save_video=False,
)

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device : {device}")
# Hyperparameters

# Reeducing learning rate over time
def linear_schedule(initial_value):
    def func(progress_remaining):
        return progress_remaining * initial_value
    return func

total_timesteps = args.steps  # the training duration in number of time steps
learning_rate_start = 7e-4  # size of gradient update step
learning_rate = linear_schedule(learning_rate_start) # reducing learning rate
gamma = 0.99  # discount factor over future rewards

policy_kwargs = {
    "features_extractor_class": CustomLSTMPolicy,
    "features_extractor_kwargs": {"features_dim": 64}  # adjust features_dim based on your network design
}

model = PPO("MlpPolicy", env, verbose=1, policy_kwargs=policy_kwargs)

#model = PPO('MlpPolicy', env, verbose=1, gamma = gamma, learning_rate = learning_rate, device = device)
model.learn(total_timesteps=total_timesteps)
model.save("PPO")

######################## For continuo training #######################################
# model = A2C.load("A2C_policy", env, device = "cpu")
# model.learn(total_timesteps=3e6)
#######################################################################################
# Configuration options
# hypp = [0.0003]
# gammas = [0.99]

# # # Training multiple models
# # for lr in learning_rates:
# #     for gamma in gammas:
# #         print(f"Training with learning rate: {lr} and gamma: {gamma}")
# #         model = PPO('MlpPolicy', env, verbose=1, gamma=gamma, learning_rate=lr, device="cpu")
# #         model.learn(total_timesteps=args.steps)
# #         model.save(f"PPO_policy_week9_channels3_wB_lr_{lr}_gamma_{gamma}")

# #model = stable_baselines3.A2C('MlpPolicy', env, verbose=1,  learning_rate = 0.0001,device="cpu")
# #model = stable_baselines3.DQN('MlpPolicy', env, verbose=1)
# #model = stable_baselines3.PPO('CnnPolicy', env, verbose=1)
# # model.learn(total_timesteps=args.steps)
# # # Modell Saving
# # #model.save("DQN_policy")
# # model.save("A2C_policy_week_9.2")
env.close()

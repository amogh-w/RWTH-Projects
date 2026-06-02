import argparse
import crafter
import stable_baselines3
from stable_baselines3 import PPO
import pygame
import tqdm
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap

parser = argparse.ArgumentParser()
parser.add_argument('--steps', type=float, default=1e7) 
parser.add_argument('--iterations', type=float, default=1000) 

args = parser.parse_args()

env = crafter.Env()
env.seed(0)

model = PPO.load("PPO_lastPres1_0.0003_gamma_0.99", env)
step = 0
i = 0
obs = env.reset() 
while i < args.iterations:
    obs = env.reset() 
    step = 0
    i += 1
    while step < args.steps:
        action, _states = model.predict(obs, deterministic=True)
        obs, _, done, info = env.step(action)
        step += 1
        print(step)
        if done: 
            water_pos = info['water_pos']
            locations = info['locations']
            print(info['dead_info'])
            break
    env.close() 

# Creating heatmap
for pos in water_pos:
    locations[pos[0], pos[1]] = -1
# Create the heatmap
sns.heatmap(locations, annot=False, vmin=0, vmax=10)
plt.savefig('heatmap.png')
plt.clf()
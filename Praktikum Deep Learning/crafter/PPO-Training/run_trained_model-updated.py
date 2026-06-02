import argparse
import crafter
import stable_baselines3
from stable_baselines3 import DQN
from stable_baselines3 import A2C
from stable_baselines3 import PPO
import pygame
import tqdm
from sb3_contrib import RecurrentPPO 
from collections import deque
from gym import spaces
import gym
import numpy as np

# Parse Arguments
parser = argparse.ArgumentParser()
parser.add_argument('--model_path', default='ppo_crafter_model')
parser.add_argument('--steps', type=float, default=100)  # 50 Steps
parser.add_argument('--render', action='store_true', help='Render the environment')
parser.add_argument('--fps', type=int, default=5, help='Frames per second for rendering')
args = parser.parse_args()

class HistoryWrapper(gym.Env):
    def __init__(self, env, history_length=15):
        self.env = env
        self.history_length = history_length # number of previous states we want to consider
        self.state_history = deque([], maxlen=history_length) # To store state history 
        
        # Original dimensions
        num_planes, height, width = 3, 10, 7
        
        # New observation space
        low = np.zeros((history_length, num_planes, height, width), dtype=np.float32)
        high = np.ones((history_length, num_planes, height, width), dtype=np.float32)
        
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
   #     print("Start")
   #     print(self.state_history)
        return np.array(self.state_history), reward, done, info
    
    # For Video 
    def render(self, size=None):
        return self.env.render(size=size)
    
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
    # For Video 
    def render(self, size=None):
        return self.env.render(size=size)


#Creating Envirionment
env = crafter.Env()
#env.seed(0) # Non Random
#env = StateActionHistoryWrapper(env) 

# env = crafter.Recorder(
#     env, 'logdir/crafter_reward-ppo/0',
#     save_stats=False,
#     save_episode=False,
#     save_video=False,
# )

################### Loading #######################################
#model = DQN.load("DQN_policy", env)
model = PPO.load("PPO-Z-20A-0.25clip-128batch-1e-4-0.995gamma-0.95gae-0.01ent-0.5vf-steps", env)
#model = PPO.load("PPO-64x64-20actE-1D.zip")
#model = RecurrentPPO.load("RecurrentPPO")
done = True
step = 0
bar = tqdm.tqdm(total=args.steps, smoothing=0)


################################ For Rendering and Running RL Live #############################
if args.render:
    pygame.init()
    screen = pygame.display.set_mode((600, 600))  
    clock = pygame.time.Clock()

while step < args.steps:
    if done:
        obs = env.reset()
        done = False
    action, _states = model.predict(obs, deterministic=False)
    obs, _, done, info = env.step(action)
    step += 1
    bar.update(1)
    
    if args.render:
        image = env.render(size=(600, 600)) 
        surface = pygame.surfarray.make_surface(image.transpose((1, 0, 2)))
        screen.blit(surface, (0, 0))
        pygame.display.flip()
        clock.tick(args.fps)

if args.render:
    pygame.quit()
env.close()

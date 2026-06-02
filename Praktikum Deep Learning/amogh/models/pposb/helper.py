import torch as th
import torch.nn as nn
from gymnasium import spaces

from stable_baselines3 import PPO
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from stable_baselines3.common.callbacks import CallbackList

import wandb
from wandb.integration.sb3 import WandbCallback

import crafter

# Custom CNN feature extractor
class CustomCNN(BaseFeaturesExtractor):
    """
    :param observation_space: (gym.Space)
    :param features_dim: (int) Number of features extracted.
        This corresponds to the number of unit for the last layer.
    """

    def __init__(self, observation_space: spaces.Box, features_dim: int = 256):
        super().__init__(observation_space, features_dim)
        # We assume CxHxW images (channels first)
        n_input_channels = observation_space.shape[0]
        self.cnn = nn.Sequential(
            nn.Conv2d(n_input_channels, 32, kernel_size=8, stride=4, padding=0),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=0),
            nn.ReLU(),
            nn.Flatten(),
        )

        # Compute shape by doing one forward pass
        with th.no_grad():
            n_flatten = self.cnn(
                th.as_tensor(observation_space.sample()[None]).float()
            ).shape[1]

        self.linear = nn.Sequential(nn.Linear(n_flatten, features_dim), nn.ReLU())

    def forward(self, observations: th.Tensor) -> th.Tensor:
        return self.linear(self.cnn(observations))

def run_PPOSB(env_name, rounds, learning_rate, mode, model_path):
    # Environment setup
    env = crafter.Env()
    env = crafter.Recorder(
        env, model_path+"\\videos",
        save_stats=True,
        save_episode=False,
        save_video=True,
    )
    
    policy_kwargs = dict(
        features_extractor_class=CustomCNN,
        features_extractor_kwargs=dict(features_dim=128),
    )

    # Initialize wandb
    config = {
        "policy_type": "CnnPolicy",
        "total_timesteps": rounds,
        "env_name": "crafter.Env",
    }

    run = wandb.init(
        project="crafter-ppo-sb",
        config=config,
        sync_tensorboard=True,  # auto-upload sb3's tensorboard metrics
        monitor_gym=True,  # auto-upload the videos of agents playing the game
        save_code=True,  # optional
    )

    # PPO model setup
    model = PPO('CnnPolicy', env, learning_rate=learning_rate, policy_kwargs=policy_kwargs, verbose=1, tensorboard_log=f"runs/{run.id}")

    # Setup WandbCallback
    wandb_callback = WandbCallback(
        gradient_save_freq=100,
        model_save_path=f"models/{run.id}",
        verbose=2,
    )

    # Learn with WandbCallback
    model.learn(total_timesteps=rounds, callback=wandb_callback)

    # Finish wandb run
    run.finish()

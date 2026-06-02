import argparse
import crafter
import stable_baselines3
from stable_baselines3 import A2C
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from stable_baselines3.common.policies import ActorCriticPolicy
import torch
import torch.nn as nn

# Argumente definieren
parser = argparse.ArgumentParser()
parser.add_argument('--outdir', default='logdir/crafter_reward-ppo/09.CNN')
parser.add_argument('--steps', type=float, default=5e1) 
parser.add_argument('--model_save_path', default='ppo_crafter_model')
args = parser.parse_args()

###################### CNN ######################################
class CNN(BaseFeaturesExtractor):
    def __init__(self, observation_space, features_dim):
        super(CNN, self).__init__(observation_space, features_dim)
        self.cnn = nn.Sequential(
            # First layer
            nn.Conv2d(1, 4, kernel_size=3, stride=1, padding=1), # Output size 4x10x7
            nn.ReLU(),
            nn.MaxPool2d(2), # Output size 4x5x3
            # Second Layer
            nn.Conv2d(4, 8, kernel_size=3, stride=1, padding=1), # output size 8x5x3
            nn.ReLU(),
            nn.MaxPool2d(2), # Output size 8x2x1
            nn.Flatten(),
            nn.Linear(8 * 2 * 1, features_dim) 
        )

    def forward(self, observations):
        return self.cnn(observations)

# Custom policy which uses the CNN
class CustomPolicy(ActorCriticPolicy):
    def __init__(self, *args, **kwargs):
        super(CustomPolicy, self).__init__(*args, **kwargs,
                                           features_extractor_class=CNN,
                                           features_extractor_kwargs={'features_dim': 256})


# Env
env = crafter.Env()
env = crafter.Recorder(
    env, args.outdir,
    save_stats=True,
    save_episode=False,
    save_video=False,
)

# Model Training
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device : {device}")

model = A2C(CustomPolicy, env, verbose=1, learning_rate = 0.0001,device="cpu")

model.learn(total_timesteps=args.steps)
model.save("A2C_policy_week_9.CNN")
env.close()

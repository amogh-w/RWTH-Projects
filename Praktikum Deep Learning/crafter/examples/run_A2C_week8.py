import argparse
import crafter
import stable_baselines3
from stable_baselines3 import A2C
import torch

# Parse Arguments
parser = argparse.ArgumentParser()
parser.add_argument('--outdir', default='logdir/crafter_reward-ppo/08.1')
parser.add_argument('--steps', type=float, default=1e7) 
parser.add_argument('--model_save_path', default='ppo_crafter_model')
args = parser.parse_args()

# Loading Environment
env = crafter.Env()
env = crafter.Recorder(
    env, args.outdir,
    save_stats=True,
    save_episode=False,
    save_video=False,
)
print("Test")
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device : {device}")
# Model training

gamma = 0.9995 # For punishing future rewards

model = stable_baselines3.A2C('MlpPolicy', env, gamma = gamma, verbose=1, device="cpu")
model.learn(total_timesteps=args.steps)
model.save("A2C_policy_week_8_new_crafter")
env.close()

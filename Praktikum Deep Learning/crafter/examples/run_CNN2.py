import argparse
import crafter
import stable_baselines3
from stable_baselines3 import A2C
import torch

# Argumente definieren
parser = argparse.ArgumentParser()
parser.add_argument('--outdir', default='logdir/crafter_reward-ppo/CNN')
parser.add_argument('--steps', type=float, default=5e3) 
parser.add_argument('--model_save_path', default='ppo_crafter_model')
args = parser.parse_args()

# Angepasste Umgebung erstellen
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

model = stable_baselines3.PPO('CnnPolicy', env, learning_rate=0.0003, verbose=1)
model.learn(total_timesteps=args.steps)
model.save("CNN_Week9")
env.close()

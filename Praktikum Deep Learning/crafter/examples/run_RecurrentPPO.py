import argparse
import crafter
import torch
from sb3_contrib import RecurrentPPO # Conflicts with other Libaries

parser = argparse.ArgumentParser()
parser.add_argument('--outdir', default='logdir/crafter_reward-ppo/RecurrentPPO')
parser.add_argument('--steps', type=float, default=1e6) 
parser.add_argument('--model_save_path', default='ppo_crafter_model')
args = parser.parse_args()

env = crafter.Env()
# env = crafter.Recorder(
#       env, args.outdir,
#       save_stats=True,
#       save_episode=False,
#       save_video=False,
#     )

# device = "cuda" if torch.cuda.is_available() else "cpu"
# print(f"Using device : {device}")

print(torch.cuda.is_available())

# Training LSTM combining with PPO
model = RecurrentPPO("MlpLstmPolicy",env, verbose=1,learning_rate = 0.0003, device = "cuda")
model.learn(total_timesteps=args.steps)
model.save("RecurrentPPO")

env.close()


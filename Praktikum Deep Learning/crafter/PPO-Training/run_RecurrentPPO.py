import argparse
import crafter
import torch
from sb3_contrib import RecurrentPPO
from stable_baselines3.common.env_util import make_vec_env

parser = argparse.ArgumentParser()
parser.add_argument('--outdir', default='logdir/crafter_reward-ppo/RecurrentPPO')
parser.add_argument('--steps', type=float, default=10000384) # 4883*2048
parser.add_argument('--model_save_path', default='ppo_crafter_model')
args = parser.parse_args()

#env = crafter.Env()
# env = crafter.Recorder(
#       env, args.outdir,
#       save_stats=True,
#       save_episode=False,
#       save_video=False,
#     )

# device = "cuda" if torch.cuda.is_available() else "cpu"
# print(f"Using device : {device}")

# Parallel Computation
num_envs = 16
env = make_vec_env(env_id=crafter.Env, n_envs=num_envs)

# Number of past states to consider
n_steps = 40

print(torch.cuda.is_available())

# Training LSTM combining with PPO
model = RecurrentPPO("MlpLstmPolicy",env, verbose=1,learning_rate = 0.0003, device = "cuda", n_steps = n_steps)
model.learn(total_timesteps=args.steps)
model.save("RecurrentPPO")

env.close()


import crafter

from stable_baselines3 import DQN

def run_DQNSB(env_name, rounds, learning_rate, mode, model_path):
    env = crafter.Env()
    env = crafter.Recorder(
        env, model_path+"\\videos",
        save_stats=True,
        save_video=False,
        save_episode=False,
    )

    model = DQN('CnnPolicy', env, learning_rate=learning_rate, verbose=1)
    model.learn(total_timesteps=rounds)
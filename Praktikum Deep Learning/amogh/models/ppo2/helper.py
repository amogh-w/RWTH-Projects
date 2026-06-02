import gym
import sys
import torch

from models.ppo2.ppo import PPO
from models.ppo2.network import FeedForwardNN
from models.ppo2.eval_policy import eval_policy


def run_PPO2(env_name, rounds, learning_rate, mode, model_path):
    """
    Main function to execute training or testing based on command-line arguments.

    Args:
        args (argparse.Namespace): Command-line arguments parsed by argparse.
    """

    env = gym.make(env_name)

    # Define hyperparameters for PPO
    hyperparameters = {
        'timesteps_per_batch': 2048, 
        'max_timesteps_per_episode': 200, 
        'gamma': 0.99, 
        'n_updates_per_iteration': 10,
        'lr': learning_rate,
        'clip': 0.2,
        'render': False,
        'render_every_i': 10
    }

    # Train or test based on mode
    if mode == 'train':
        train(env=env, hyperparameters=hyperparameters, rounds=rounds, actor_model_path=model_path+"\\actor.pth", critic_model_path=model_path+"\\critic.pth")
    elif mode == 'test':
        test(env=env, actor_model_path=model_path)
    else:
        print("Error: Invalid mode specified. Use 'train' or 'test'.", flush=True)
        sys.exit(0)

def train(env, hyperparameters, rounds, actor_model_path, critic_model_path):
    """
    Trains the PPO model on the given environment.

    Args:
        env (gym.Env): The environment to train on.
        hyperparameters (dict): Hyperparameters for the PPO model.
        actor_model_path (str): Path to the actor model file for resuming training.
        critic_model_path (str): Path to the critic model file for resuming training.

    Raises:
        SystemExit: If only one of actor_model_path or critic_model_path is provided.
    """
    print("Training", flush=True)

    # Initialize PPO model
    model = PPO(policy_class=FeedForwardNN, env=env, **hyperparameters)

    # Load pre-trained models if provided
    # if actor_model_path and critic_model_path:
    #     print(f"Loading models from {actor_model_path} and {critic_model_path}...", flush=True)
    #     model.actor.load_state_dict(torch.load(actor_model_path))
    #     model.critic.load_state_dict(torch.load(critic_model_path))
    #     print("Models successfully loaded.", flush=True)
    # elif actor_model_path or critic_model_path:
    #     print("Error: Either both actor and critic models must be specified or neither.", flush=True)
    #     sys.exit(0)
    # else:
    #     print("Training from scratch.", flush=True)

    # Train PPO model
    model.learn(total_timesteps=rounds)

def test(env, actor_model_path):
    """
    Tests the policy using the given actor model.

    Args:
        env (gym.Env): The environment to test the policy on.
        actor_model_path (str): Path to the actor model file.

    Raises:
        SystemExit: If the actor model path is not specified.
    """
    print(f"Testing model {actor_model_path}", flush=True)

    if not actor_model_path:
        print("Error: No model file specified. Exiting.", flush=True)
        sys.exit(0)

    # Extract environment dimensions
    obs_dim = env.observation_space.shape[0]
    act_dim = env.action_space.shape[0]

    # Initialize policy
    policy = FeedForwardNN(obs_dim, act_dim)
    policy.load_state_dict(torch.load(actor_model_path))

    # Evaluate the policy
    eval_policy(policy=policy, env=env, render=True)
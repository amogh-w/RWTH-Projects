import argparse
from models.ppo1.helper import run_PPO1
from models.ppo2.helper import run_PPO2
from models.pposb.helper import run_PPOSB
from models.dqn1.helper import run_DQN1
from models.dqnsb.helper import run_DQNSB
from utils import get_current_datetime_formatted, calculate_time_difference
import time

def parse_args():
    parser = argparse.ArgumentParser(description="Run RL models on Gym environments")
    parser.add_argument('--model', type=str, required=True, help='Model to use')
    parser.add_argument('--env_name', type=str, required=True, help='Gym environment to use')
    parser.add_argument('--rounds', type=int, required=True, help='Number of training rounds')
    parser.add_argument('--learning_rate', type=float, required=True, help='Value of the Learning Rate')
    parser.add_argument('--mode', type=str, required=True, help='Train or Test the Model')
    parser.add_argument('--model_path', type=str, required=True, help='Path to Save or Load the Model')
    return parser.parse_args()

def main():
    args = parse_args()

    start = get_current_datetime_formatted()
    f = open("timer.txt", "a")
    print("Time Start for {}".format(args), start, file=f)
    f.close()

    if args.model == "ppo1":
        run_PPO1(args.env_name, args.rounds, args.learning_rate, args.mode, args.model_path)

    if args.model == "ppo2":
        run_PPO2(args.env_name, args.rounds, args.learning_rate, args.mode, args.model_path)

    if args.model == "pposb":
        run_PPOSB(args.env_name, args.rounds, args.learning_rate, args.mode, args.model_path)

    if args.model == "dqn1":
        run_DQN1(args.env_name, args.rounds, args.learning_rate, args.mode, args.model_path)

    if args.model == "dqnsb":
        run_DQNSB(args.env_name, args.rounds, args.learning_rate, args.mode, args.model_path)


    end = get_current_datetime_formatted()
    time_taken = calculate_time_difference(start, end)
    f = open("timer.txt", "a")
    print("Time End for {}".format(args), end, file=f)
    print("Time taken in Seconds for {}".format(args), time_taken, file=f)
    print("="*10, file=f)
    f.close()


if __name__ == '__main__':
    main()
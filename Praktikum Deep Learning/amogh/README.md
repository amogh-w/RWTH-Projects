# Folder Structure

```
.
├── crafter                   # Crafter code from github.com/danijar/crafter
├── logdir                    # Directory containing all log files
├── models                    # Source code for PPO, DQN, Dreamer, with/without Stable Baselines
├── notebooks                 # Jupyter Interactive Notebooks for analysis of runs
├── main.py                   # Entry point
├── utils.py                  # Utility functions
├── requirements.yml          # Requirement files for setting up the environment
├── timer.txt                 # Track the runtime of the script
└── README.md
```

# Installing Crafter 1.8.3

```
cd crafter
pip install -e .
```

# Compatiblity Help

- Based on my experience, various versions of the Gym, Gymnasium, and Stable Baselines libraries are available.
- Following are exact versions are used for my experiments.

```
gym==0.21.0
gymnasium==0.29.1
stable-baselines3==1.8.0
```

- Keep in mind the specific version dependency of NumPy and Setuptools

```
numpy==1.26.3
setuptools==65.5.0
```


# Models

|       	| CartPole-v0 	| Acrobot-v1 	| Pendulum-v1 	| Crafter-Original 	| Crafter-Modified 	|
|-------	|-------------	|------------	|-------------	|------------------	|------------------	|
| PPO1  	| ✅           	| ✅          	| 🔴           	| 🔴                	| 🔴                	|
| PPO2  	| 🔴            | 🔴          	| ✅           	| 🔴                	| 🔴                	|
| PPOSB 	| ✅           	| ✅          	| ✅           	| ✅                	| ✅                	|
| DQN1  	| ✅           	| ✅          	| 🔴           	| 🔴                	| 🔴                	|
| DQNSB 	| ✅           	| ✅          	| ✅           	| ✅                	| ✅                	|

# Running the Models

- `--model ppo1|ppo2|pposb|dqn1|dqnsb`: Select the model you want to use.
- `--env_name CartPole-v0|Acrobot-v1|Pendulum-v1|Crafter`: Select the environment you want to use.
- `--rounds 1000|5000|10000`: Specify the number of rounds.
- `--learning_rate 3e-03|3e-04|3e-05`: Specify the learning rate.
- `--mode train|test`: Select the mode of training or testing the model.
- `--model_path \abc\models\xyz`: Select the path where model checkpoints and logs will be stored.

# Examples

```
python main.py --model dqn1 --env_name Pendulum-v1 --rounds 10 --learning_rate 3e-03 --mode train --model_path C:\Projects\ai-survival-island\amogh\models\dqn1
```
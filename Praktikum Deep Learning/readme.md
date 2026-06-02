# Amogh's Folder

Since we have worked in different versions of crafter and different versions of gym libaries, due to compatilibity issues, I have kept all my python files in my `amogh` folder.

## Folder Structure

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

## Installing Crafter 1.8.3

```
cd crafter
pip install -e .
```

## Compatiblity Help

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

## Models

|       	| CartPole-v0 	| Acrobot-v1 	| Pendulum-v1 	| Crafter-Original 	| Crafter-Modified 	|
|-------	|-------------	|------------	|-------------	|------------------	|------------------	|
| PPO1  	| ✅           	| ✅          	| 🔴           	| 🔴                	| 🔴                	|
| PPO2  	| 🔴            | 🔴          	| ✅           	| 🔴                	| 🔴                	|
| PPOSB 	| ✅           	| ✅          	| ✅           	| ✅                	| ✅                	|
| DQN1  	| ✅           	| ✅          	| 🔴           	| 🔴                	| 🔴                	|
| DQNSB 	| ✅           	| ✅          	| ✅           	| ✅                	| ✅                	|

## Running the Models

- `--model ppo1|ppo2|pposb|dqn1|dqnsb`: Select the model you want to use.
- `--env_name CartPole-v0|Acrobot-v1|Pendulum-v1|Crafter`: Select the environment you want to use.
- `--rounds 1000|5000|10000`: Specify the number of rounds.
- `--learning_rate 3e-03|3e-04|3e-05`: Specify the learning rate.
- `--mode train|test`: Select the mode of training or testing the model.
- `--model_path \abc\models\xyz`: Select the path where model checkpoints and logs will be stored.

## Examples

```
python main.py --model ppo1 --env_name CartPole-v0 --rounds 300 --learning_rate 3e-03 --mode train --model_path C:\Projects\ai-survival-island\amogh\models\ppo1

python main.py --model pposb --env_name Crafter-Original --rounds 300 --learning_rate 3e-03 --mode train --model_path C:\Projects\ai-survival-island\amogh\models\pposb

python main.py --model dqn1 --env_name Pendulum-v1 --rounds 10 --learning_rate 3e-03 --mode train --model_path C:\Projects\ai-survival-island\amogh\models\dqn1
```


# Crafter
## Structure
- `crafter` contains the modified crafter environment code
- `crafter/examples` contains Tests/files with regards to RL and LLM. File run_LLM.py contains Prompt Engineering file with LLM.
- 'crafter/PPO-Training contains Models and Tests with regards to PPO, run_trained_model_updated.py for Rendering trained Agent
- Branch uemit with Zombies, main branch without zombies


## Policy Evaluation
Evaluation in folder [`crafter/examples/evaluation`](crafter/examples/evaluation)

### Collect Data for Evaluation

**Run a trained policy to collect evaluation stats**
- Use [`model_evaluation.py`](crafter/examples/evaluation/model_evaluation.py) to run a trained policy for a given number of episodes on the crafter environment. Each episode runs on a different random map seed.
- Stores relevant data from each episode in the folder [`evaluation_stats`](crafter/examples/evaluation/evaluation_stats/).
- Examples:
   ```sh
   cd ./crafter/

   # Random policy with default settings
   python3 -m examples.evaluation.model_evaluation --model_type=Random

   # Random policy with customized settings
   python3 -m examples.evaluation.model_evaluation --model_type=Random_some_additional_info --outdir=examples/evaluation/logdir/random_some_additional_info --steps=1000 --episodes=10 --seed=100
   ```

**Add another policy**
- Use the class `Agent` in [`model_evaluation.py`](crafter/examples/evaluation/model_evaluation.py) as an abstraction for your policy class. Customize the `__init__` method and how the policy decides actions based on given observations.
- Add your policy type to the `model_type` case distinction in [`model_evaluation.py`](crafter/examples/evaluation/model_evaluation.py).

**Optional: Render every episode**
- Example:
   ```sh
   python3 -m examples.evaluation.model_evaluation --model_type=Random --render --fps=20
   ```

**Optional: Create a Heat Map**
- Create a heat map in addition to the evaluation stats. In this mode, the policy runs the given number of episodes on the same (random) map seed if no seed is specified.
- A picture of the map seed is stored in the folder [`map_of_terrain`](crafter/examples/evaluation/map_of_terrain/).
- The positions of the agent are stored in the folder [`heatmap_data`](crafter/examples/evaluation/heatmap_data/). If more than one episode is run, the average of the positions of all episodes is calculated.
- Example:
   ```sh
   python3 -m examples.evaluation.model_evaluation --create_heatmap --seed=100
   ```

Further information about CLI arguments can be found in [`model_evaluation.py`](crafter/examples/evaluation/model_evaluation.py) under "CLI ARGUMENTS".

### Visualize Data
- Use the Jupyter Notebook in [`display_eval_stats.ipynb`](crafter/examples/evaluation/display_eval_stats.ipynb) to get an overview of all collected evaluation stats. Plots of all these stats are generated afterward.
- Generate heat maps for the agent positions with the corresponding map seed as the background image.



# Other Environments

## Banana Environment

### Structure
- `islandrl` contains our custom environments, utility functions and experiments that we ran.
- `islandrl/cli` contains data classes for CLI arguments and flags. You can use these in your experiment scripts. There
   is a class called `CommonArgs` that represents the common arguments an experiment should have. You can then extend
   this if you want. Take a look at the `phi2-banana-v0` experiment for an example. I created these interfaces because a
   a lot of libraries and scripts out there use different CLI argument and flag names. Now we can unify them under the
   same names. I took advantage of this in both banana agents of week three.
- `islandrl/env` contains our custom Gymnasium environments. As of now, this is only `Banana-v0`.
- `islandrl/experiments` contains a folder for each week of the lab. Experiments you ran should be placed in the
  corresponding folder.
- `islandrl/llm` contains the code for an LLM agent that uses prompts to make a decision. Right now it works with
   Huggingface models only. This can be extended and modified for other model providers like `ollama` and `langchain`.
   Even online hosted models could be hooked into this if desired. If the need arises, feel free to implement this!
- `islandrl/utils` contains various utility functions that can be used for your experiment scripts. The functions are
   well documented and their purpose is made clear.
   
- `scripts` contains scripts to run experiments and update environment and build files.
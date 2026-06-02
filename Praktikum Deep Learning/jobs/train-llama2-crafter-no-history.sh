#!/usr/bin/zsh 

### Job Parameters 
#SBATCH --time=00:30:00
#SBATCH --job-name=train-llama2-crafter
#SBATCH --output=train-llama2-crafter-stdout.%J.txt
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --account=lect0121

# Loading the lmod environment we require.
module load GCCcore/.11.3.0
module load Python/3.10.4
module load CUDA/11.8.0

echo "Current working directory: $(pwd)"
ls -gah

# Sourcing the cluster Python environment. 
source .env/bin/activate

# Running the actual script.
srun env PYTHONPATH="$(pwd)" python islandrl/experiments/week12/train-crafter-llama2-no-history.py --cuda \
--verbose \
--track \
--wandb_project_name ai-island \
--wandb_entity auth0-u0tge \
--exp_name llama2-crafter-finetuning-no-history \
--seed 1719902073 \
--checkpoint 500 \
--episodes 160

#!/usr/bin/zsh 

### Job Parameters 
#SBATCH --time=00:15:00
#SBATCH --job-name=train-llama3-crafter
#SBATCH --output=train-llama3-crafter-stdout.%J.txt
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
source .venv/bin/activate

# Running the actual script.
srun python islandrl/experiments/week9/train-llama3-crafter.py --cuda \
--verbose \
--track \
--wandb_project_name ai-island \
--wandb_entity auth0-u0tge \
--exp_name llama3-crafter-fine-tuning-terminate-tokens \
--seed 1719902073 \
--checkpoint 500 \
--episodes 160

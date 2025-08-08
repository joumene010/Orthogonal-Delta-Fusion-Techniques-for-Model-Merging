#!/bin/bash
#SBATCH --job-name=opcm_fusion
#SBATCH --time=0-08:00:00
#SBATCH --partition=long
#SBATCH --cpus-per-task=10
#SBATCH --gres=gpu:rtx8000:1
#SBATCH --mem=32G
#SBATCH --ntasks=1
#SBATCH --output=logs/opcm_fusion_%j.out
#SBATCH --error=logs/opcm_fusion_%j.err

echo "Starting OPCM fusion experiment"

mkdir -p logs
mkdir -p checkpoints/opcm_merged

module load anaconda/3
module load cuda/11.8
conda activate mila_project

cd /home/mila/b/benj/scratch/mila_project/opcm
export PYTHONPATH="${PYTHONPATH}:$(pwd)"

echo "Current directory: $(pwd)"
echo "Python path: $PYTHONPATH"

# Run OPCM evaluation
python evaluate_opcm.py \
  --model-path checkpoints/opcm_merged \
  --tasks sst2 cola mrpc \
  --output-dir results/opcm_eval


echo "OPCM evaluation finished!"

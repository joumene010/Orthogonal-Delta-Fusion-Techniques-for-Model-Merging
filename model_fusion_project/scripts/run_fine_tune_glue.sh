#!/bin/bash
#SBATCH --job-name=FineTuneGLUE
#SBATCH --time=0-08:00:00
#SBATCH --partition=long
#SBATCH --cpus-per-task=10
#SBATCH --gres=gpu:rtx8000:1
#SBATCH --mem=32G
#SBATCH --ntasks=1
#SBATCH --output=logs/fine_tune_%j.out
#SBATCH --error=logs/fine_tune_%j.err

echo "Running GLUE fine-tuning for task $1..."

# Create logs directory if it doesn't exist
mkdir -p logs

# Load required modules
module load anaconda/3
module load cuda/11.8

# Activate conda environment
conda activate mila_project

# Navigate to the project directory
cd /home/mila/b/benj/scratch/mila_project/model_fusion_project

# Set environment variables
export PYTHONPATH="${PYTHONPATH}:$(pwd)"
export CUDA_LAUNCH_BLOCKING=1
export TORCH_USE_CUDA_DSA=1

# Run the fine-tuning script with the specified task
python fine_tune_glue.py --task_name "$1" --output_dir fine_tune_results/$SLURM_JOB_ID
echo "Fine-tuning completed for task $1."
#!/bin/bash
#SBATCH --job-name=FusionExperiment
#SBATCH --time=0-08:00:00
#SBATCH --partition=long
#SBATCH --cpus-per-task=10
#SBATCH --gres=gpu:l40s:1
#SBATCH --mem=32G
#SBATCH --ntasks=1
#SBATCH --array=1
#SBATCH --output=logs/fusion_experiment_%A_%a.out
#SBATCH --error=logs/fusion_experiment_%A_%a.err

# Define array of fusion methods
fusion_methods=(
    OrthogonalDeltasPerLayerNormV1Fixed
)

# Get the fusion method for this array task
fusion_method=${fusion_methods[$((SLURM_ARRAY_TASK_ID-1))]}

echo "Running fusion experiment with method: $fusion_method"
echo "SLURM Array Task ID: $SLURM_ARRAY_TASK_ID"
echo "SLURM Array Job ID: $SLURM_ARRAY_JOB_ID"

mkdir -p logs
module load anaconda/3
module load cuda/11.8
conda activate mila_project

cd /home/mila/b/benj/scratch/mila_project/model_fusion_project
export PYTHONPATH="${PYTHONPATH}:$(pwd)"
export CUDA_LAUNCH_BLOCKING=1
export TORCH_USE_CUDA_DSA=1

# Create method-specific output directory
output_dir="fusion_results/${fusion_method}"
mkdir -p "$output_dir"

python experiment.py --fusion "$fusion_method" --wandb --output-dir "$output_dir"

echo "Fusion experiment completed for method: $fusion_method"

 

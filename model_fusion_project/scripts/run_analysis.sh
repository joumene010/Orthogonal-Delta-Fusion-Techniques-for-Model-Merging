#!/bin/bash
#SBATCH --job-name=FusionAnalysis
#SBATCH --time=0-01:00:00
#SBATCH --partition=long
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --ntasks=1
#SBATCH --output=logs/fusion_analysis_%j.out
#SBATCH --error=logs/fusion_analysis_%j.err

echo "Running fusion results analysis..."

mkdir -p logs
mkdir -p analysis_output
module load anaconda/3
conda activate mila_project

cd /home/mila/b/benj/scratch/mila_project/model_fusion_project
export PYTHONPATH="${PYTHONPATH}:$(pwd)"

# Run the analysis
python scripts/analyze_fusion_results.py \
    --results-dir fusion_results \
    --output-dir analysis_output

echo "Analysis completed. Check analysis_output/ for results."

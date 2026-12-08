#!/bin/bash
#SBATCH --job-name=crop_data
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8      # matches the 8 parallel workers
#SBATCH --mem=32G              # enough for image processing
#SBATCH --mail-type=FAIL,END
#SBATCH --mail-user=<your-email>
#SBATCH --output=/path/to/code/Phase6_Binary_Classification/logs/crop_%j.out
#SBATCH --error=/path/to/code/Phase6_Binary_Classification/logs/crop_%j.err

echo "======================================================"
echo "🔪 Starting NIfTI Cropping Job (CPU Only)"
echo "Job ID: $SLURM_JOB_ID"
echo "Date: $(date)"
echo "======================================================"

source ~/miniconda3/etc/profile.d/conda.sh
conda activate crohn_vlm

# folder that holds the Python script
cd /path/to/code/Phase6_Binary_Classification/scripts/data/

python -u crop_niftis.py

echo "======================================================"
echo "✅ Cropping finished at $(date)"
echo "======================================================"
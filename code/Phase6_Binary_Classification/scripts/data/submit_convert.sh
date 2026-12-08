#!/bin/bash
#SBATCH --job-name=convert_png_max
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16      # matches max_workers in the script
#SBATCH --mem=64G               # memory for image processing
#SBATCH --mail-type=FAIL,END
#SBATCH --mail-user=<your-email>
#SBATCH --output=/path/to/code/Phase6_Binary_Classification/logs/convert_%j.out
#SBATCH --error=/path/to/code/Phase6_Binary_Classification/logs/convert_%j.err

echo "======================================================"
echo "📸 Starting PNG Extraction for 6,223 scans"
echo "Job ID: $SLURM_JOB_ID"
echo "Date: $(date)"
echo "======================================================"

source ~/miniconda3/etc/profile.d/conda.sh
conda activate crohn_vlm

cd /path/to/code/Phase6_Binary_Classification/scripts/data/

# -u so the progress bar shows live in the log
python -u convert_maximal_to_png.py

echo "======================================================"
echo "✅ Done at $(date)"
echo "======================================================"
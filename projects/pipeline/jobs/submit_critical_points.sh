#!/bin/bash
#SBATCH --job-name=critical_points
#SBATCH --output=logs/critical_points_%j.out
#SBATCH --error=logs/critical_points_%j.err
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G

# THE critical-points table of one box (build_critical_points_job.py; registry product critical_points).
# Usage (from the repository root):  sbatch projects/pipeline/jobs/submit_critical_points.sh cis25 [extra job arguments]

BOX=${1:?usage: sbatch projects/pipeline/jobs/submit_critical_points.sh <box> [--gate 0.6 ...]}
shift

source "${CONDA_BASE:-$HOME/miniconda3}/etc/profile.d/conda.sh"
conda activate pd39

cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
if [ ! -f projects/pipeline/jobs/build_critical_points_job.py ]; then
    echo "run sbatch from the repository root (projects/pipeline/jobs/build_critical_points_job.py not found in $(pwd))" >&2
    exit 1
fi
mkdir -p logs

python projects/pipeline/jobs/build_critical_points_job.py "$BOX" "$@"

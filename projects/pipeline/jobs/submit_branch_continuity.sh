#!/bin/bash
#SBATCH --job-name=branch_continuity
#SBATCH --output=logs/branch_continuity_%j.out
#SBATCH --error=logs/branch_continuity_%j.err
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G

# The spatial-continuity check of one box's anchor histories (check_branch_continuity_job.py; registry product branch_continuity).
# Usage (from the repository root):  sbatch projects/pipeline/jobs/submit_branch_continuity.sh cis25 [extra job arguments]

BOX=${1:?usage: sbatch projects/pipeline/jobs/submit_branch_continuity.sh <box> [--links starid ...]}
shift

source "${CONDA_BASE:-$HOME/miniconda3}/etc/profile.d/conda.sh"
conda activate pd39

cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
if [ ! -f projects/pipeline/jobs/check_branch_continuity_job.py ]; then
    echo "run sbatch from the repository root (projects/pipeline/jobs/check_branch_continuity_job.py not found in $(pwd))" >&2
    exit 1
fi
mkdir -p logs

python projects/pipeline/jobs/check_branch_continuity_job.py "$BOX" "$@"

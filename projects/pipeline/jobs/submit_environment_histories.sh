#!/bin/bash
#SBATCH --job-name=environment_histories
#SBATCH --output=logs/environment_histories_%j.out
#SBATCH --error=logs/environment_histories_%j.err
#SBATCH --time=08:00:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G

# The environment histories of one box (build_environment_histories_job.py; registry product environment_histories).
# Usage (from the repository root):  sbatch projects/pipeline/jobs/submit_environment_histories.sh cis25 [extra job arguments]

BOX=${1:?usage: sbatch projects/pipeline/jobs/submit_environment_histories.sh <box> [--anchors 134,125 --sphere 2.0 ...]}
shift

source "${CONDA_BASE:-$HOME/miniconda3}/etc/profile.d/conda.sh"
conda activate pd39

cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
if [ ! -f projects/pipeline/jobs/build_environment_histories_job.py ]; then
    echo "run sbatch from the repository root (projects/pipeline/jobs/build_environment_histories_job.py not found in $(pwd))" >&2
    exit 1
fi
mkdir -p logs

python projects/pipeline/jobs/build_environment_histories_job.py "$BOX" "$@"

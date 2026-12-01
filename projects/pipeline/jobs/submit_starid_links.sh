#!/bin/bash
#SBATCH --job-name=starid_links
#SBATCH --output=logs/starid_links_%A_%a.out
#SBATCH --error=logs/starid_links_%A_%a.err
#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=32G
#SBATCH --array=0-3

# Star-ID merger-tree links of one run (build_starid_links_job.py; registry product starid_links).
# Usage (from the repository root):  sbatch projects/pipeline/jobs/submit_starid_links.sh cis25
# The pairs are split into 4 contiguous chunks; finished files are skipped on resubmit.
# m100n1024: raise --mem (the z = 0 star IDs of both snapshots sit in memory).

SIM=${1:?usage: sbatch projects/pipeline/jobs/submit_starid_links.sh <sim>}

source "${CONDA_BASE:-$HOME/miniconda3}/etc/profile.d/conda.sh"
conda activate pd39

cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
if [ ! -f projects/pipeline/jobs/build_starid_links_job.py ]; then
    echo "run sbatch from the repository root (projects/pipeline/jobs/build_starid_links_job.py not found in $(pwd))" >&2
    exit 1
fi
mkdir -p logs

python projects/pipeline/jobs/build_starid_links_job.py "$SIM" --ntasks "${SLURM_ARRAY_TASK_COUNT:-4}" --task "${SLURM_ARRAY_TASK_ID:-0}"

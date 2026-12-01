#!/bin/bash
#SBATCH --job-name=nonreciprocal_links
#SBATCH --output=logs/nonreciprocal_links_%j.out
#SBATCH --error=logs/nonreciprocal_links_%j.err
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G

# Count the non-reciprocal star-ID main links of one box (count_nonreciprocal_links_job.py).
# Usage (from the repository root):  sbatch projects/pipeline/jobs/submit_nonreciprocal_links.sh cis25 [extra job arguments]

BOX=${1:?usage: sbatch projects/pipeline/jobs/submit_nonreciprocal_links.sh <box> [--mmin 1e8 ...]}
shift

source "${CONDA_BASE:-$HOME/miniconda3}/etc/profile.d/conda.sh"
conda activate pd39

cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
if [ ! -f projects/pipeline/jobs/count_nonreciprocal_links_job.py ]; then
    echo "run sbatch from the repository root (projects/pipeline/jobs/count_nonreciprocal_links_job.py not found in $(pwd))" >&2
    exit 1
fi
mkdir -p logs

python projects/pipeline/jobs/count_nonreciprocal_links_job.py "$BOX" "$@"

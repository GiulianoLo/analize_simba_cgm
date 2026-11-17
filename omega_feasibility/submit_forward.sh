#!/bin/bash
#SBATCH --job-name=omega_fwd
#SBATCH --output=logs/omega_fwd_%j.out
#SBATCH --error=logs/omega_fwd_%j.err
#SBATCH --time=03:00:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G

# Forward tracking of the OMEGA analogues to z = 0 and their critical points (omega_feasibility/forward.py).
# Catalogue columns only (snapshots 026 -> 151, one read per catalogue per box); needs the high-z product
# of submit.sh. Submit from the repository root:  sbatch omega_feasibility/submit_forward.sh

source "${CONDA_BASE:-$HOME/miniconda3}/etc/profile.d/conda.sh"
conda activate pd39

cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
if [ ! -f omega_feasibility/forward.py ]; then
    echo "run sbatch from the repository root (omega_feasibility/ not found in $(pwd))" >&2
    exit 1
fi
mkdir -p logs

python -u -m omega_feasibility.forward --sims cis25 cis100

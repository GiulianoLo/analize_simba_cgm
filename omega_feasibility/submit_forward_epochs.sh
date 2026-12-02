#!/bin/bash
#SBATCH --job-name=omega_fep
#SBATCH --output=logs/omega_fep_%A_%a.out
#SBATCH --error=logs/omega_fep_%A_%a.err
#SBATCH --time=06:00:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=24G

# Multi-epoch OMEGA-like cohorts (omega_feasibility/forward_epochs.py). Submit from the repository root.
#
#   1. bulk: every galaxy of every m25n512 snapshot 026 -> 151 (catalogue columns, true O/H / N/O / C/O and SFR10/100
#      of the galaxies with >= 30 stars, star-ID links from the previous snapshot). 16 tasks of ~8 contiguous
#      snapshots, at most 4 at once (CR_Core: --mem reserves nothing, so throttle). Finished snapshots are skipped,
#      so a failed task can simply be resubmitted:
#        sbatch --array=0-15%4 omega_feasibility/submit_forward_epochs.sh bulk
#
#   2. post: select, tracks, stats, figure (needs every bulk file and forward_cohorts_members.csv; minutes,
#      a login node is fine too):
#        sbatch omega_feasibility/submit_forward_epochs.sh post
#      -> output/omega_feasibility/forward_epochs.md, forward_epochs_cis25_residuals.csv,
#         output/omega_feasibility/figures/fig_forward_epochs.{pdf,png}

MODE=${1:-post}

source "${CONDA_BASE:-$HOME/miniconda3}/etc/profile.d/conda.sh"
conda activate pd39

cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
if [ ! -f omega_feasibility/forward_epochs.py ]; then
    echo "run sbatch from the repository root (omega_feasibility/ not found in $(pwd))" >&2
    exit 1
fi
mkdir -p logs

case "$MODE" in
    bulk)
        NT=${SLURM_ARRAY_TASK_COUNT:-16}
        python -u -m omega_feasibility.forward_epochs --stage bulk --sims cis25 \
            --ntasks "$NT" --task "${SLURM_ARRAY_TASK_ID:-0}"
        ;;
    post)
        python -u -m omega_feasibility.forward_epochs --stage select tracks stats figure --sims cis25
        ;;
    *)
        echo "unknown mode $MODE (bulk | post)" >&2; exit 1 ;;
esac

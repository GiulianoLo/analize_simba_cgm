#!/bin/bash
#SBATCH --job-name=omega_fcoh
#SBATCH --output=logs/omega_fcoh_%A_%a.out
#SBATCH --error=logs/omega_fcoh_%A_%a.err
#SBATCH --time=06:00:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=24G

# Forward cohorts (omega_feasibility/forward_cohorts.py), the parts that need the cluster. Submit from the repo root:
#
#   0. m25n512 forward walk (cohorts already selected: forward_cohorts_members.csv), star-ID descendant links, the
#      archaeological SFHs (star ages at z~0.41 / before merging), then stats + figures (~15-30 min on the cluster):
#        sbatch omega_feasibility/submit_forward_cohorts.sh walk25
#
#   1. m100n1024 cohorts + forward walk (star-ID links, 026 -> 151; ~1 h):
#        sbatch omega_feasibility/submit_forward_cohorts.sh walk100
#
#   2. m25n512 particle quantities of the members (SFR10/SFR100, true O/H, C/O, N/O), snapshots 026 -> 129, as an
#      array: 13 tasks of 8 snapshots each, at most 4 at once (CR_Core: --mem reserves nothing, so throttle).
#      Needs output/cis25/omega_feasibility/forward_cohorts_tracks.npz (step 0).
#      Finished snapshots are skipped, so a failed task can simply be resubmitted.
#        sbatch --array=0-12%4 omega_feasibility/submit_forward_cohorts.sh particles25
#      then, once all tasks are done (login node is fine, ~1 min):
#        python -m omega_feasibility.forward_cohorts --stage collect stats figure --sims cis25

MODE=${1:-walk100}

source "${CONDA_BASE:-$HOME/miniconda3}/etc/profile.d/conda.sh"
conda activate pd39

cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
if [ ! -f omega_feasibility/forward_cohorts.py ]; then
    echo "run sbatch from the repository root (omega_feasibility/ not found in $(pwd))" >&2
    exit 1
fi
mkdir -p logs

case "$MODE" in
    walk25)
        python -u -m omega_feasibility.forward_cohorts --stage walk sfh_arch collect stats figure --sims cis25
        ;;
    walk100)
        python -u -m omega_feasibility.forward_cohorts --stage select walk --sims cis100
        ;;
    particles25)
        NT=${SLURM_ARRAY_TASK_COUNT:-13}
        python -u -m omega_feasibility.forward_cohorts --stage particles --sims cis25 \
            --ntasks "$NT" --task "${SLURM_ARRAY_TASK_ID:-0}"
        ;;
    *)
        echo "unknown mode $MODE (walk25 | walk100 | particles25)" >&2; exit 1 ;;
esac

#!/bin/bash
#SBATCH --job-name=omega_lines
#SBATCH --output=logs/omega_lines_%j.out
#SBATCH --error=logs/omega_lines_%j.err
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G

# Synthesizer nebular lines of the OMEGA analogues (omega_feasibility/lines.py), three steps:
#   1. pd39:   build_catalogue --stages stars   young (< LINE_AGE_MAX_MYR) star particles at snaps 026/030/036
#   2. $SYNTH_ENV: lines.py --stage lines       per-particle Cloudy-grid lines + PyNeb Te / O/H / C/O / N/O, SFR(Ha)
#   3. pd39:   lines.py --stage figures         omega_e_lines, omega_f_line_bias, lines_numbers.json, lines_tables.md
# and the Synthesizer spectra of the same galaxies (omega_feasibility/spectra.py), three more:
#   4. pd39:   build_catalogue --stages allstars   every star particle (any age) of the same galaxies
#   5. $SYNTH_ENV: spectra.py --stage spectra   stellar + nebular continuum, every grid line; M_UV, beta, EWs, xi_ion
#   6. pd39:   spectra.py --stage figures       omega_g_spectra, omega_h_analogue_spectra, omega_i_spec_quantities
# Skip steps with STEPS="2 3" (e.g. after changing a line knob only), STEPS="4 5 6" (the spectra only; they need the
# line products of steps 1-3 and the forward matches, forward.py).
#
# One-time setup, on a login node (Synthesizer 1.x needs Python >= 3.10, pd39 is 3.9). A plain venv on the cluster's
# Python 3.11 (statically linked, no module needed at run time), found at $HOME/venvs/synth:
#   /mnt/opt/tools/cc7/python/3.11.5-x86_64-gcc930/bin/python -m venv ~/venvs/synth && source ~/venvs/synth/bin/activate
#   pip install cosmos-synthesizer pyneb pandas    # 1.3.1 and 1.3.2 both verified (identical results)
#   synthesizer-init                              # creates ~/.local/share/Synthesizer/{grids,data}
# The grid (config.LINE_GRID): data-service release 239, built with Synthesizer 1.0.2, 3.9 GB:
#   G=$HOME/.local/share/Synthesizer/grids/bpass-2.2.1-bin_chabrier03-0.1,300.0_cloudy-c23.01-sps-resolution0p05.hdf5
#   curl -L -o "$G" https://data.synthesizer-project.org/v1/releases/239/download
#   echo "4aa0cb7b5d2ddc2c6b0f6e35e65eb07ddcc0c80f2f31d8c47193359ac65e926c  $G" | sha256sum -c
# (another grid directory: export SYNTHESIZER_GRID_DIR before submitting; another env: export SYNTH_ENV=<venv dir,
#  conda env dir or conda env name>.)
# Submit from the repository root:  sbatch omega_feasibility/submit_lines.sh

source "${CONDA_BASE:-$HOME/miniconda3}/etc/profile.d/conda.sh"
STEPS="${STEPS:-1 2 3 4 5 6}"
# the Synthesizer env: a venv (has bin/activate) or a conda env (path or name)
if [ -z "$SYNTH_ENV" ]; then
    for d in "$HOME/venvs/synth" "$HOME/miniforge3/envs/synth"; do
        [ -d "$d" ] && { SYNTH_ENV="$d"; break; }
    done
    SYNTH_ENV="${SYNTH_ENV:-synth}"
fi
synth_on()  { if [ -f "$SYNTH_ENV/bin/activate" ] && [ ! -d "$SYNTH_ENV/conda-meta" ]; then source "$SYNTH_ENV/bin/activate"; else conda activate "$SYNTH_ENV"; fi; }
synth_off() { if type deactivate >/dev/null 2>&1 && [ -n "$VIRTUAL_ENV" ]; then deactivate; else conda deactivate; fi; }

cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
if [ ! -f omega_feasibility/lines.py ]; then
    echo "run sbatch from the repository root (omega_feasibility/ not found in $(pwd))" >&2
    exit 1
fi
mkdir -p logs
set -e

if [[ " $STEPS " == *" 1 "* ]]; then
    conda activate pd39
    python -u -m omega_feasibility.build_catalogue --sims cis25 cis100 --stages stars
    conda deactivate
fi
if [[ " $STEPS " == *" 2 "* || " $STEPS " == *" 5 "* ]]; then
    synth_on
    echo "Synthesizer env: $SYNTH_ENV ($(command -v python))"
    python - <<'PY'   # preflight: fail before any work if a package or the grid is missing
import importlib.util, os, sys
sys.path.insert(0, os.getcwd())
miss = [m for m in ("synthesizer", "pyneb", "pandas", "h5py", "scipy", "unyt") if importlib.util.find_spec(m) is None]
if miss:
    sys.exit(f"missing in the Synthesizer env: {miss} (pip install {' '.join(miss)})")
from omega_feasibility import config as C
from synthesizer import __version__ as v
gdir = C.LINE_GRID_DIR or os.environ.get("SYNTHESIZER_GRID_DIR") or os.path.expanduser("~/.local/share/Synthesizer/grids")
g = os.path.join(gdir, C.LINE_GRID + ".hdf5")
if not os.path.exists(g):
    sys.exit(f"grid not found: {g} (download command in the header of submit_lines.sh)")
print(f"synthesizer {v}, grid {g} ({os.path.getsize(g) / 1e9:.2f} GB)")
PY
    if [[ " $STEPS " == *" 2 "* ]]; then
        python -u -m omega_feasibility.lines --stage lines --sims cis25 cis100 --nthreads "${SLURM_CPUS_PER_TASK:-1}"
    fi
    synth_off
fi
if [[ " $STEPS " == *" 3 "* ]]; then
    conda activate pd39
    python -u -m omega_feasibility.lines --stage figures
    conda deactivate
fi
if [[ " $STEPS " == *" 4 "* ]]; then
    conda activate pd39
    python -u -m omega_feasibility.build_catalogue --sims cis25 cis100 --stages allstars
    conda deactivate
fi
if [[ " $STEPS " == *" 5 "* ]]; then
    synth_on
    python -u -m omega_feasibility.spectra --stage spectra --sims cis25 cis100 --nthreads "${SLURM_CPUS_PER_TASK:-1}"
    synth_off
fi
if [[ " $STEPS " == *" 6 "* ]]; then
    conda activate pd39
    python -u -m omega_feasibility.spectra --stage figures
fi

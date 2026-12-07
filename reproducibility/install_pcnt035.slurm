#!/bin/bash
#SBATCH --job-name=BM_PCNT_INSTALL
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
#SBATCH --time=01:00:00

set -eo pipefail

source ~/brainmaps_env.sh

module load python/3.11.12-xa3gulo

unset PYTHONPATH

PY311="$(command -v python3)"

"$PY311" -c 'import sys; assert sys.version_info[:2] == (3,11)'

bash "$REPO/reproducibility/install_pcnt035.sh" "$PY311"

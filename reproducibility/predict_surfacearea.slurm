#!/bin/bash
#SBATCH --job-name=BM_SURFACEAREA
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=01:00:00

set -eo pipefail

source ~/brainmaps_env.sh

module load python/3.11.12-xa3gulo

unset PYTHONPATH

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

PCNPY="$BASE/code/envs/brainmaps_pcnt035_py311/bin/python"

"$PCNPY" -u "$REPO/reproducibility/predict_surfacearea.py"

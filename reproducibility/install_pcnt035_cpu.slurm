#!/bin/bash
#SBATCH --job-name=BM_PCNT_CPU
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
#SBATCH --time=01:00:00

set -eo pipefail

source ~/brainmaps_env.sh
module load python/3.11.12-xa3gulo
unset PYTHONPATH

ENV="$BASE/code/envs/brainmaps_pcnt035_py311"
W="$ROOT/sources/wheels/pcntoolkit035"
CPU="$ROOT/sources/wheels/pcnt_cpu"

(cd "$W" && sha256sum -c SHA256SUMS.txt)
(cd "$CPU" && sha256sum -c SHA256SUMS.txt)

python3 -m venv "$ENV"

"$ENV/bin/python" -m pip install \
    --no-index \
    --find-links="$W" \
    --find-links="$CPU" \
    "torch==2.6.0+cpu" \
    "pcntoolkit==0.35.0" \
    "numpy<2"

"$ENV/bin/python" -m pip check

"$ENV/bin/python" - <<'PY'
import torch
from importlib.metadata import version
from pcntoolkit.normative import predict
from pcntoolkit.util.utils import create_design_matrix

assert torch.version.cuda is None
assert version("pcntoolkit") == "0.35.0"

print("Torch:", torch.__version__)
print("PCNtoolkit:", version("pcntoolkit"))
print("PASS_PCNT_ENVIRONMENT")
PY

"$ENV/bin/python" -m pip freeze \
    > "$REPO/reproducibility/requirements_pcnt035.txt"

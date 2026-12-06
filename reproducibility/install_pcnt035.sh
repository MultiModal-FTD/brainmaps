#!/usr/bin/env bash
set -eo pipefail

source ~/brainmaps_env.sh

module load python/3.11

unset PYTHONPATH

ENV="$BASE/code/envs/brainmaps_pcnt035"
WHEELS="$ROOT/sources/wheels/pcntoolkit035"

echo "===== VERIFY WHEELS ====="

(
    cd "$WHEELS"
    test -s SHA256SUMS.txt
    sha256sum -c SHA256SUMS.txt
)

echo "===== CREATE ENVIRONMENT ====="

python3 --version
python3 -m venv "$ENV"

echo "===== INSTALL DEPENDENCIES ====="

"$ENV/bin/python" -m pip install \
    --no-index \
    --find-links="$WHEELS" \
    "pcntoolkit==0.35.0" \
    "numpy<2"

"$ENV/bin/python" -m pip check

echo "===== VALIDATE ENVIRONMENT ====="

"$ENV/bin/python" - <<'PY'
import inspect
from importlib.metadata import version
from pcntoolkit.normative import predict
from pcntoolkit.util.utils import create_design_matrix

for p in [
    "pcntoolkit", "numpy", "scipy",
    "pandas", "scikit-learn", "bspline"
]:
    print(p, version(p))

print("predict:", inspect.signature(predict))
print("create_design_matrix:",
      inspect.signature(create_design_matrix))

print("PASS_PCNT_ENVIRONMENT")
PY

"$ENV/bin/python" -m pip freeze \
    > "$REPO/reproducibility/requirements_pcnt035.txt"

"$ENV/bin/python" --version \
    > "$REPO/reproducibility/python_pcnt035.txt"

echo "PASS_ENVIRONMENT_FREEZE"

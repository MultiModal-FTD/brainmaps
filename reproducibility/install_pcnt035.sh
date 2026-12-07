#!/usr/bin/env bash
set -eo pipefail

source ~/brainmaps_env.sh

unset PYTHONPATH

PY311="${1:-$(command -v python3.11 || true)}"

if [ -z "$PY311" ] || [ ! -x "$PY311" ]; then
    echo "Provide the absolute Python 3.11 executable path."
    exit 1
fi

"$PY311" - <<'PY'
import sys

print(sys.executable)
print(sys.version)

assert sys.version_info[:2] == (3, 11)
PY

ENV="$BASE/code/envs/brainmaps_pcnt035_py311"
WHEELS="$ROOT/sources/wheels/pcntoolkit035"

(
    cd "$WHEELS"
    test -s SHA256SUMS.txt
    sha256sum -c SHA256SUMS.txt
)

"$PY311" -m venv "$ENV"

"$ENV/bin/python" -m pip install \
    --no-index \
    --find-links="$WHEELS" \
    "pcntoolkit==0.35.0" \
    "numpy<2"

"$ENV/bin/python" -m pip check

"$ENV/bin/python" - <<'PY'
import sys
import inspect
from importlib.metadata import version
from pcntoolkit.normative import predict
from pcntoolkit.util.utils import create_design_matrix

assert sys.version_info[:2] == (3, 11)
assert version("pcntoolkit") == "0.35.0"

print("Python:", sys.version)
print("PCNtoolkit:", version("pcntoolkit"))
print("NumPy:", version("numpy"))
print("SciPy:", version("scipy"))
print("Predict:", inspect.signature(predict))
print("Design:", inspect.signature(create_design_matrix))

print("PASS_PCNT_ENVIRONMENT")
PY

"$ENV/bin/python" -m pip freeze \
    > "$REPO/reproducibility/requirements_pcnt035.txt"

"$ENV/bin/python" --version \
    > "$REPO/reproducibility/python_pcnt035.txt"

echo "PASS_ENVIRONMENT_FREEZE"

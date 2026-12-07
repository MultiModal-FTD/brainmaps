#!/usr/bin/env bash
set -eo pipefail

source ~/brainmaps_env.sh

"$PY" - <<'PY'
import os
import json
from pathlib import Path

root = Path(os.environ["ROOT"])
repo = Path(os.environ["REPO"])

src = root/"sources/developmental_mri/pcn_braincharts"

nb = next(src.rglob("apply_normative_models_sa.ipynb"))

data = json.loads(nb.read_text())

keywords = [
    "predict(",
    "create_design_matrix",
    "warp",
    "site_ids",
    "linspace",
    "arange",
    "phenotypes",
    "centile",
    "model_path",
    "modelpath"
]

lines = []

for i, cell in enumerate(data["cells"]):

    if cell["cell_type"] != "code":
        continue

    code = "".join(cell.get("source", []))

    if any(k.lower() in code.lower() for k in keywords):

        lines.extend([
            f"\n===== CELL {i} =====",
            code
        ])

report = "\n".join(lines)

out = root/"harmonization/surfacearea"

out.mkdir(parents=True, exist_ok=True)

(out/"source_prediction_specification.txt").write_text(report)

print(report)

print("\nPASS_PREDICTION_SPECIFICATION")
PY

#!/usr/bin/env bash
set -eo pipefail

source ~/brainmaps_env.sh

"$PY" - <<'PY'
import os
import pandas as pd
from pathlib import Path

root = Path(os.environ["ROOT"])
out = root/"harmonization/surfacearea"

models = pd.read_csv(
    out/"normative_model_inventory.tsv",
    sep="\t"
)

regions = pd.read_csv(
    out/"atlas116_area_coverage.tsv",
    sep="\t"
)

print("===== MODEL PHENOTYPES =====")
print(models.phenotype_directory.to_string(index=False))

print("===== ANATOMICAL LABELS =====")
print(regions[
    ["hemisphere", "source_id", "source_label"]
].to_string(index=False))

assert len(models) == 150
assert len(regions) == 148

print("PASS_LABEL_INVENTORY")
PY

#!/usr/bin/env bash
set -eo pipefail

source ~/brainmaps_env.sh

"$PY" - <<'PY'
import os
import pandas as pd
from pathlib import Path

root = Path(os.environ["ROOT"])

d = root/"sources/developmental_mri/pcn_braincharts"

models = sorted(
    (d/"models/surfacearea_40K_66sites").rglob(
        "NM_0_0_estimate.pkl"
    )
)

rows = []

for p in models:
    rows.append({
        "model":str(p.relative_to(d)),
        "model_directory":str(p.parent.relative_to(d)),
        "phenotype_directory":p.parent.parent.name,
        "size_bytes":p.stat().st_size
    })

df = pd.DataFrame(rows)

assert len(df) == 150
assert (df.size_bytes > 0).all()

out = root/"harmonization/surfacearea"

out.mkdir(parents=True,exist_ok=True)

df.to_csv(
    out/"normative_model_inventory.tsv",
    sep="\t",index=False
)

print(df.head(15).to_string(index=False))
print(df.tail(15).to_string(index=False))

print("\n===== PHENOTYPE DEFINITIONS =====")

for p in sorted(d.rglob("phenotypes_sa*.txt")):
    print("\nFILE:",p.relative_to(d))
    print(p.read_text()[:10000])

print("\n===== SITE DEFINITIONS =====")

for p in sorted(d.rglob("site_ids_sa*.txt")):
    print("\nFILE:",p.relative_to(d))
    print(p.read_text()[:3000])

print("\n===== SOURCE PARCEL LABELS =====")

q = pd.read_csv(
    out/"atlas116_area_coverage.tsv",
    sep="\t"
)

print(q[[
    "hemisphere","source_id","source_label"
]].to_string(index=False))

print("PASS_NORMATIVE_MODEL_INVENTORY")
PY

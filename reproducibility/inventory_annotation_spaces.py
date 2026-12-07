import os
import re
import pandas as pd
from pathlib import Path

root = Path(os.environ["ROOT"])
dest = root/"catalogue/audit"
dest.mkdir(parents=True, exist_ok=True)

records = []

for f in sorted(root.rglob("*")):

    if not f.is_file():
        continue

    rel = f.relative_to(root)

    if rel.parts[0] in (
        "sources","tmp","logs","qc","catalogue"
    ):
        continue

    if not f.name.endswith((
        ".tsv",".tsv.gz",".csv",".csv.gz"
    )):
        continue

    path = str(rel).lower()

    atlas = re.search(
        r"atlas[_-]?(116|416)(?!\d)", path
    )

    if atlas:
        space = "atlas"+atlas.group(1)
    elif any(x in path for x in (
        "native","genome_wide_epigenomics",
        "atac_regional"
    )):
        space = "native_or_genomic"
    else:
        space = "unresolved"

    records.append({
        "family":rel.parts[0],
        "file":str(rel),
        "candidate_space":space,
        "size_bytes":f.stat().st_size,
        "spatial_validation":"PENDING"
    })

df = pd.DataFrame(records)

df.to_csv(
    dest/"annotation_space_inventory.tsv",
    sep="\t", index=False
)

print(df.groupby(
    ["family","candidate_space"]
).size().to_string())

print("PASS_SPACE_INVENTORY")

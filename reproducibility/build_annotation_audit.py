import os
import json
import pandas as pd
from pathlib import Path

root = Path(os.environ["ROOT"])

dest = root/"catalogue/audit"
dest.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(
    Path(os.environ["REPO"]) / "catalogue/approved_annotations.tsv",
    sep="\t"
)

assert len(df) == 606

df.insert(
    0, "annotation_id",
    [f"ANN_{i:04d}" for i in range(1,len(df)+1)]
)

df["native_extraction_status"] = "UNVERIFIED"
df["atlas116_status"] = "UNVERIFIED"
df["atlas416_status"] = "UNVERIFIED"
df["evidence_file"] = ""
df["qc_status"] = "PENDING"
df["limitations"] = ""

target = dest/"annotation_coverage_audit.tsv"

# Preserve any previously completed manual mappings.
if not target.exists():
    df.to_csv(target, sep="\t", index=False)

records = []

for f in root.rglob("*"):

    if not f.is_file():
        continue

    rel = f.relative_to(root)

    if rel.parts[0] in ("sources","tmp","logs"):
        continue

    if rel.parts[:2] == ("catalogue","audit"):
        continue

    if not f.name.endswith((
        ".tsv", ".tsv.gz", ".txt",
        ".json", ".csv", ".csv.gz",
        ".npy", ".npz"
    )):
        continue

    records.append({
        "path":str(rel),
        "filename":f.name,
        "size_bytes":f.stat().st_size,
        "family":rel.parts[0]
    })

inventory = pd.DataFrame(records)

inventory.to_csv(
    dest/"extraction_evidence_inventory.tsv",
    sep="\t", index=False
)

summary = df.groupby("worksheet").size()

summary.rename("n_approved").to_csv(
    dest/"approved_category_counts.tsv",
    sep="\t"
)

print(summary.to_string())

print(json.dumps({
    "status":"PASS_AUDIT_INITIALIZATION",
    "n_approved_annotations":len(df),
    "n_evidence_files":len(inventory),
    "coverage_verified":False
},indent=2))

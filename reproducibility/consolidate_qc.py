import os
import json
import pandas as pd
from pathlib import Path

root = Path(os.environ["ROOT"])
dest = root/"qc/consolidated"
dest.mkdir(parents=True, exist_ok=True)

records = []

for f in sorted(root.rglob("*.json")):

    rel = f.relative_to(root)

    if rel.parts[0] in ("sources","tmp","logs"):
        continue

    if rel.parts[:2] == ("qc","consolidated"):
        continue

    try:
        d = json.loads(f.read_text())
    except Exception:
        continue

    if not isinstance(d, dict):
        continue

    if "status" not in d:
        continue

    records.append({
        "family":rel.parts[0],
        "file":str(rel),
        "status":str(d["status"]),
        "details":json.dumps(d, default=str)
    })

df = pd.DataFrame(records)

assert not df.empty

df.to_csv(
    dest/"all_qc_reports.tsv",
    sep="\t", index=False
)

summary = (
    df.groupby(["family","status"])
    .size().rename("count").reset_index()
)

summary.to_csv(
    dest/"qc_summary.tsv",
    sep="\t", index=False
)

review = df[~df.status.str.startswith("PASS")]

review.to_csv(
    dest/"reports_requiring_review.tsv",
    sep="\t", index=False
)

print(summary.to_string(index=False))
print("Reports:", len(df))
print("Non-PASS reports:", len(review))
print("PASS_QC_REGISTRY_BUILD")

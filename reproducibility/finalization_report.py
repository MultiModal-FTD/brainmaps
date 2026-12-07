import os
import json
import pandas as pd
from pathlib import Path
from collections import Counter

root = Path(os.environ["ROOT"])
repo = Path(os.environ["REPO"])
out = root / "qc/finalization"

out.mkdir(parents=True, exist_ok=True)

records = []

for p in sorted(root.rglob("*.json")):

    if "sources" in p.relative_to(root).parts:
        continue

    if out in p.parents:
        continue

    try:
        obj = json.loads(p.read_text())
    except Exception:
        continue

    if not isinstance(obj, dict):
        continue

    status = obj.get("status")

    if status is None:
        continue

    records.append({
        "report": str(p.relative_to(root)),
        "status": str(status),
        "requires_review": not str(status).startswith("PASS")
    })

qc = pd.DataFrame(records)

qc.to_csv(
    out / "all_status_reports.tsv",
    sep="\t", index=False
)

review = qc[qc.requires_review]

review.to_csv(
    out / "outstanding_qc.tsv",
    sep="\t", index=False
)

# Surface-area completion
sa = root / "harmonization/surfacearea/native_predictions"
predictions = sorted(sa.glob("*.tsv"))

valid_predictions = 0

for p in predictions:
    try:
        df = pd.read_csv(p, sep="\t")
        if (
            len(df) == 342
            and df["median_area"].notna().all()
            and (df["median_area"] > 0).all()
        ):
            valid_predictions += 1
    except Exception:
        pass

# Locate the original approved annotation dictionary
catalogues = list(repo.rglob("approved_annotations.tsv"))
catalogues += list(
    (root / "catalogue").rglob("approved_annotations.tsv")
)

catalogue_records = []

for p in catalogues:
    df = pd.read_csv(p, sep="\t")
    catalogue_records.append({
        "path": str(p),
        "n_annotations": len(df)
    })

pd.DataFrame(catalogue_records).to_csv(
    out / "approved_catalogues.tsv",
    sep="\t", index=False
)

# Inventory final extracted tables
inventory = []

for family in [
    "transcriptomics",
    "cellular_molecular",
    "multiscale",
    "integration",
    "harmonization"
]:

    directory = root / family

    if not directory.exists():
        continue

    for p in directory.rglob("*"):

        if not p.is_file():
            continue

        if not p.name.endswith((".tsv", ".tsv.gz")):
            continue

        inventory.append({
            "family": family,
            "file": str(p.relative_to(root)),
            "size_bytes": p.stat().st_size
        })

inv = pd.DataFrame(inventory)

inv.to_csv(
    out / "final_extraction_inventory.tsv",
    sep="\t", index=False
)

summary = {
    "status": "FINAL_REVIEW_REQUIRED",
    "surfacearea_expected_models": 150,
    "surfacearea_prediction_files": len(predictions),
    "surfacearea_valid_predictions": valid_predictions,
    "n_qc_reports": len(qc),
    "n_reports_requiring_review": len(review),
    "n_extracted_tables": len(inv),
    "approved_catalogues": catalogue_records,
    "status_counts": dict(Counter(qc.status)),
    "annotation_level_validation_complete": False,
    "scientific_freeze": False
}

(out / "finalization_summary.json").write_text(
    json.dumps(summary, indent=2)
)

(out / "finalization_summary.txt").write_text(
    json.dumps(summary, indent=2)
)

print(json.dumps(summary, indent=2))

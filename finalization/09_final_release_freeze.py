import os
import hashlib
import pandas as pd
from pathlib import Path

root = Path(os.environ["ROOT"])
out = root/"final_release"

records = []

for folder in [
    "transcriptomics",
    "cellular_molecular",
    "multiscale",
    "integration"
]:
    for p in sorted((root/folder).rglob("*")):
        if not p.is_file():
            continue

        if not p.name.endswith((".tsv", ".tsv.gz", ".txt")):
            continue

        h = hashlib.sha256()

        with p.open("rb") as f:
            for chunk in iter(lambda: f.read(1048576), b""):
                h.update(chunk)

        records.append({
            "file": str(p.relative_to(root)),
            "bytes": p.stat().st_size,
            "sha256": h.hexdigest()
        })

pd.DataFrame(records).to_csv(
    out/"master_extraction_manifest.tsv",
    sep="\t", index=False
)

audit = pd.read_csv(
    out/"approved_annotation_audit.tsv", sep="\t"
)

flags = pd.read_csv(
    out/"epigenomic_qc_flags.tsv", sep="\t"
)

unresolved = int(
    (audit.audit_status == "UNRESOLVED").sum()
)

summary = [
    "BRAINMAPS — FINAL EXTRACTION RELEASE CANDIDATE",
    "",
    f"Extracted files: {len(records)}",
    f"Approved annotations audited: {len(audit)}",
    f"Exact identifier matches: {len(audit)-unresolved}",
    f"Unresolved annotations: {unresolved}",
    f"Epigenomic numerical QC flags: {len(flags)}",
    "",
    "Native anatomical measurements remain separate.",
    "Exact identifier matches require source verification.",
    "Scientific freeze: REVIEW_REQUIRED"
]

(out/"FINAL_RELEASE_REPORT.txt").write_text(
    "\n".join(summary) + "\n"
)

print("\n".join(summary))

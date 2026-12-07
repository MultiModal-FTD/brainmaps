import os
import re
import pandas as pd
from pathlib import Path
from collections import defaultdict

root = Path(os.environ["ROOT"])
repo = Path(os.environ["REPO"])
out = root/"final_release"

approved = pd.read_csv(
    repo/"catalogue/approved_annotations.tsv",
    sep="\t"
)

assert len(approved) == 606

def norm(s):
    s = str(s).strip()
    if s.startswith("AHBA::"):
        s = s.split("::", 1)[1]
    return re.sub(r"[^a-z0-9]", "", s.lower())

index = defaultdict(set)

# Index feature identifiers from actual extracted matrices
# and annotation registries, not merely source filenames.

for n in [116,416]:
    d = root/f"integration/atlas{n}_freeze_v1"

    p = d/"biological_annotations.tsv.gz"

    x = pd.read_csv(p, sep="\t", index_col=0)

    if len(x) == n:
        for c in x.columns:
            if x[c].notna().any():
                index[norm(c)].add(
                    (str(p.relative_to(root)), str(c))
                )

    elif len(x.columns) == n:
        for label, row in x.iterrows():
            if row.notna().any():
                index[norm(label)].add(
                    (str(p.relative_to(root)), str(label))
                )
    else:
        raise ValueError(f"Unresolved orientation: {p}")

# Search explicit feature identifiers in extracted registries.
identifier_columns = {
    "gene", "gene_symbol", "symbol",
    "annotation", "annotation_label",
    "cell_label", "feature", "marker",
    "pathway", "label"
}

for folder in [
    "transcriptomics", "cellular_molecular", "multiscale"
]:
    for p in (root/folder).rglob("*.tsv"):
        if not any(k in p.name.lower() for k in [
            "registry", "dictionary", "coverage",
            "annotation", "signature"
        ]):
            continue

        x = pd.read_csv(p, sep="\t", low_memory=False)

        for c in x.columns:
            if c.lower() not in identifier_columns:
                continue

            for value in x[c].dropna().unique():
                index[norm(value)].add(
                    (str(p.relative_to(root)), str(value))
                )

records = []

for i, row in approved.iterrows():
    label = str(row["Annotation label"])
    matches = sorted(index.get(norm(label), set()))

    records.append({
        **row.to_dict(),
        "annotation_id": f"B{i+1:04d}",
        "exact_identifier_matches": len(matches),
        "evidence_files": ";".join(
            sorted({m[0] for m in matches})
        ),
        "matched_features": ";".join(
            sorted({m[1] for m in matches})
        ),
        "audit_status": (
            "EXACT_MATCH_REVIEW_SOURCE"
            if matches else
            "UNRESOLVED"
        )
    })

audit = pd.DataFrame(records)

audit.to_csv(
    out/"approved_annotation_audit.tsv",
    sep="\t", index=False
)

audit.groupby([
    "Biological category", "audit_status"
]).size().unstack(fill_value=0).to_csv(
    out/"annotation_coverage_summary.tsv", sep="\t"
)

audit[audit.audit_status == "UNRESOLVED"].to_csv(
    out/"unresolved_annotations.tsv",
    sep="\t", index=False
)

print(audit.audit_status.value_counts())
print("Total audited:", len(audit))

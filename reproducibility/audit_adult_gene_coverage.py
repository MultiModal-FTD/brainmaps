import os
import json
import pandas as pd
from pathlib import Path

root = Path(os.environ["ROOT"])
dest = root/"catalogue/audit"
dest.mkdir(parents=True, exist_ok=True)

approved = pd.read_csv(
    Path(os.environ["REPO"]) / "catalogue/approved_annotations.tsv",
    sep="\t"
)

genes = set(
    (Path(os.environ["REPO"]) / "catalogue/approved_adult_genes.txt")
    .read_text().split()
)

print("Approved adult genes:", len(genes))

records = []

for atlas in (116, 416):

    source = (
        root/f"transcriptomics/atlas{atlas}"
        /"approved_gene_coverage.tsv"
    )

    df = pd.read_csv(source, sep="\t")

    print("Atlas:", atlas)
    print("Columns:", df.columns.tolist())
    print(df.head().to_string(index=False))

    candidates = [
        c for c in df.columns
        if c.lower() in (
            "gene", "gene_symbol", "symbol",
            "gene_name", "annotation"
        )
    ]

    assert candidates, "Gene identifier column unresolved"

    col = candidates[0]

    for gene in sorted(genes):

        matched = df[df[col].astype(str) == gene]

        records.append({
            "gene":gene,
            "atlas":atlas,
            "coverage_record_found":not matched.empty,
            "coverage_record":(
                matched.to_json(orient="records")
                if not matched.empty else ""
            ),
            "evidence_file":str(source.relative_to(root))
        })

result = pd.DataFrame(records)

result.to_csv(
    dest/"adult_gene_coverage_evidence.tsv",
    sep="\t", index=False
)

print(result.groupby("atlas")
      .coverage_record_found.agg(["sum","count"]))

print("PASS_GENE_EVIDENCE_MATCHING")

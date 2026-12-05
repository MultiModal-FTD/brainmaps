#!/usr/bin/env python3

import argparse
import json
from pathlib import Path

import abagen
import numpy as np
import pandas as pd

parser = argparse.ArgumentParser()
parser.add_argument("--root", required=True)
parser.add_argument("--atlas", type=int, choices=[116, 416],
                    required=True)
parser.add_argument("--catalogue", required=True)
args = parser.parse_args()

root = Path(args.root)
catalogue = Path(args.catalogue)
name = f"atlas{args.atlas}"

out = root / "transcriptomics" / name
out.mkdir(parents=True, exist_ok=True)

atlas = (
    root / "atlases" / f"{name}_image_path.txt"
).read_text().strip()

atlas_info = root / "atlases" / f"{name}_abagen_info.csv"
data_dir = root / "sources" / "ahba"

approved = [
    line.strip()
    for line in (
        catalogue / "approved_adult_genes.txt"
    ).read_text().splitlines()
    if line.strip()
]

assert len(set(approved)) == 303

labels = pd.Index(
    range(1, args.atlas + 1),
    name="region_id"
)

print(f"Processing {name}", flush=True)
print(f"Atlas: {atlas}", flush=True)
print(f"Abagen: {abagen.__version__}", flush=True)

donors, counts, report = abagen.get_expression_data(
    atlas,
    atlas_info=str(atlas_info),
    data_dir=str(data_dir),
    donors="all",
    ibf_threshold=0.5,
    probe_selection="diff_stability",
    donor_probes="aggregate",
    lr_mirror=None,
    missing=None,
    tolerance=2,
    sample_norm="srs",
    gene_norm="srs",
    norm_matched=True,
    norm_structures=False,
    region_agg="donors",
    agg_metric="mean",
    corrected_mni=True,
    reannotated=True,
    return_donors=True,
    return_counts=True,
    return_report=True,
    n_proc=1,
    verbose=2
)

assert len(donors) == 6

frames = []

for donor, expression in donors.items():

    expression = expression.reindex(labels)

    expression.to_csv(
        out / f"donor_{donor}_expression.tsv.gz",
        sep="\t",
        compression="gzip"
    )

    frames.append(expression)

combined = pd.concat(
    frames,
    keys=list(donors),
    names=["donor", "region_id"]
)

expression = combined.groupby(
    level="region_id"
).mean().reindex(labels)

coverage = combined.notna().groupby(
    level="region_id"
).sum().reindex(labels)

expression.to_csv(
    out / "all_genes.tsv.gz",
    sep="\t",
    compression="gzip"
)

coverage.to_csv(
    out / "gene_donor_coverage.tsv.gz",
    sep="\t",
    compression="gzip"
)

available = [
    gene for gene in approved
    if gene in expression.columns
]

missing = [
    gene for gene in approved
    if gene not in expression.columns
]

expression.reindex(columns=approved).to_csv(
    out / "approved_genes.tsv",
    sep="\t"
)

pd.DataFrame({
    "annotation_label": approved,
    "retained": [
        gene in expression.columns
        for gene in approved
    ],
    "regions_with_data": [
        int(expression[gene].notna().sum())
        if gene in expression.columns else 0
        for gene in approved
    ]
}).to_csv(
    out / "approved_gene_coverage.tsv",
    sep="\t",
    index=False
)

memberships = pd.read_csv(
    catalogue / "approved_annotations.tsv",
    sep="\t"
)

memberships = memberships[
    memberships["worksheet"].str.startswith("gene_")
].copy()

memberships["retained_in_AHBA"] = (
    memberships["Annotation label"].isin(expression.columns)
)

memberships.to_csv(
    out / "gene_memberships.tsv",
    sep="\t",
    index=False
)

counts.to_csv(
    out / "sample_counts.tsv",
    sep="\t"
)

(out / "abagen_methods.txt").write_text(str(report))

qc = {
    "atlas": name,
    "n_regions": len(expression),
    "n_donors": len(donors),
    "n_genes_retained": len(expression.columns),
    "n_approved_genes": len(approved),
    "n_approved_retained": len(available),
    "n_approved_missing": len(missing),
    "missing_approved_genes": missing,
    "regions_without_expression": [
        int(i) for i in expression.index[
            expression.isna().all(axis=1)
        ]
    ],
    "abagen_version": abagen.__version__,
    "status": "EXTRACTION_COMPLETE_QC_PENDING"
}

(out / "extraction_qc.json").write_text(
    json.dumps(qc, indent=2)
)

print(json.dumps(qc, indent=2))
print("PASS_TRANSCRIPTOME_EXTRACTION")


import os
import numpy as np
import pandas as pd
from pathlib import Path

root = Path(os.environ["ROOT"])
repo = Path(os.environ["REPO"])
base = root/"transcriptomics/brainspan_native"

approved = pd.read_csv(
    repo/"catalogue/approved_annotations.tsv", sep="\t"
)

approved = approved[
    approved.worksheet.eq("developmental_expression")
]

genes = set(
    approved["Annotation label"]
    .str.split("|", regex=False).str[0]
    .str.strip().str.upper()
)

assert len(genes) == 12

features = pd.read_csv(
    base/"developmental_features.tsv.gz",
    sep="\t",
    usecols=["row_num", "gene_symbol"]
).drop_duplicates()

features["gene_symbol"] = (
    features.gene_symbol.astype(str).str.upper()
)

features = features[
    features.gene_symbol.isin(genes)
]

records = []

for chunk in pd.read_csv(
    base/"developmental_trajectories.tsv.gz",
    sep="\t", chunksize=500000
):
    x = chunk.merge(features, on="row_num")
    if len(x):
        records.append(x)

x = pd.concat(records, ignore_index=True)

# Explicit operational age boundaries, in years.
stages = {
    "Infancy expression": (0, 2),
    "Childhood expression": (2, 12),
    "Adolescent expression": (12, 18)
}

outputs = []

for stage, (lo, hi) in stages.items():

    z = x[
        x.age_years_from_birth.ge(lo)
        & x.age_years_from_birth.lt(hi)
    ].copy()

    z = z[
        np.isfinite(z.mean_expression)
        & z.n_donors.gt(0)
    ]

    z["weighted_expression"] = (
        z.mean_expression * z.n_donors
    )

    g = z.groupby([
        "row_num", "gene_symbol",
        "structure_id", "structure_acronym"
    ]).agg(
        weighted_sum=("weighted_expression", "sum"),
        donor_age_observations=("n_donors", "sum"),
        n_sampled_ages=("age_years_from_birth", "nunique"),
        min_age=("age_years_from_birth", "min"),
        max_age=("age_years_from_birth", "max")
    ).reset_index()

    g["expression"] = (
        g.weighted_sum / g.donor_age_observations
    )

    g["measurement"] = stage
    g["age_lower"] = lo
    g["age_upper_exclusive"] = hi
    g["spatial_resolution"] = "native_BrainSpan"

    outputs.append(g)

out = pd.concat(outputs, ignore_index=True)

out.to_csv(
    base/"approved_stage_expression.tsv",
    sep="\t", index=False
)

coverage = (
    out.groupby(["gene_symbol", "measurement"])
    .structure_id.nunique()
    .unstack(fill_value=0)
    .reindex(sorted(genes), fill_value=0)
    .reindex(columns=list(stages), fill_value=0)
)

coverage.to_csv(
    base/"approved_stage_coverage.tsv", sep="\t"
)

print(coverage.to_string())
print("\nExtracted records:", len(out))
print("Available annotations:", int((coverage > 0).sum().sum()))
print("Expected annotations: 36")

assert (coverage > 0).sum().sum() == 36

print("PASS_BRAINSPAN_STAGE_EXTRACTION")

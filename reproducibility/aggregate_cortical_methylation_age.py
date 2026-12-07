import os
import csv
import gzip
import json
import numpy as np
import pandas as pd
from pathlib import Path

root = Path(os.environ["ROOT"])
src = root / "sources/epigenomics/GSE59685"
out = root / "cellular_molecular/cortical_clock"

pred = pd.read_csv(
    out / "cortical_clock_sample_predictions.tsv",
    sep="\t"
)

mapping = pd.read_csv(
    src / "GSE59685_SampleBarcode_Re-analyzedGSMs_NewGSMs.txt.gz",
    sep="\t", dtype=str
).rename(columns={
    "Sample_Barcode": "sample_barcode",
    "NEW_GSMs": "gsm"
})

metadata = {}

with gzip.open(
    src / "GSE59685_series_matrix.txt.gz", "rt"
) as f:

    for row in csv.reader(f, delimiter="\t"):

        if not row:
            continue

        key = row[0]

        if key == "!series_matrix_table_begin":
            break

        if key == "!Sample_geo_accession":
            metadata["gsm"] = row[1:]

        elif key == "!Sample_source_name_ch1":
            metadata["region"] = row[1:]

        elif key == "!Sample_characteristics_ch1":
            name = row[1].split(":", 1)[0].strip().lower()

            metadata[name] = [
                x.split(":", 1)[-1].strip()
                for x in row[1:]
            ]

meta = pd.DataFrame(metadata)

assert meta.gsm.is_unique
assert mapping.sample_barcode.is_unique

df = pred.merge(
    mapping[["sample_barcode", "gsm"]],
    on="sample_barcode",
    how="left",
    validate="one_to_one"
)

df = df.merge(
    meta,
    on="gsm",
    how="left",
    validate="many_to_one"
)

assert df.gsm.notna().all()
assert df.region.notna().all()
assert len(df) == len(pred)

assert (
    df.sample_barcode.astype(str) ==
    df.barcode.astype(str)
).all(), "Barcode metadata mismatch"

df["chronological_age"] = pd.to_numeric(
    df["age.brain"], errors="coerce"
)

df["methylation_age_gap"] = (
    df.predicted_methylation_age -
    df.chronological_age
)

df.to_csv(
    out / "cortical_clock_sample_metadata.tsv",
    sep="\t", index=False
)

regions = [
    "frontal cortex",
    "entorhinal cortex",
    "superior temporal gyrus"
]

cortex = df[
    df.region.isin(regions) &
    df["ad.disease.status"].isin(["C", "AD"])
].dropna(subset=[
    "chronological_age",
    "predicted_methylation_age",
    "subjectid"
]).copy()

# Equal donor weighting within region.
donors = cortex.groupby(
    ["region", "ad.disease.status", "subjectid"],
    as_index=False
).agg(
    chronological_age=("chronological_age", "mean"),
    methylation_age=("predicted_methylation_age", "mean"),
    methylation_age_gap=("methylation_age_gap", "mean")
)

profiles = donors.groupby(
    ["region", "ad.disease.status"],
    as_index=False
).agg(
    n_donors=("subjectid", "nunique"),
    mean_chronological_age=("chronological_age", "mean"),
    mean_methylation_age=("methylation_age", "mean"),
    sd_methylation_age=("methylation_age", "std"),
    mean_age_gap=("methylation_age_gap", "mean"),
    sd_age_gap=("methylation_age_gap", "std")
)

profiles.to_csv(
    out / "cortical_clock_regional_profiles.tsv",
    sep="\t", index=False
)

donors.to_csv(
    out / "cortical_clock_donor_profiles.tsv",
    sep="\t", index=False
)

qc = {
    "status": "PASS_CLOCK_METADATA_AGGREGATION",
    "n_matched_samples": len(df),
    "n_cortical_samples": len(cortex),
    "n_cortical_donors": cortex.subjectid.nunique(),
    "n_regions": cortex.region.nunique(),
    "atlas_projection": False
}

(out / "regional_qc.json").write_text(
    json.dumps(qc, indent=2)
)

print(json.dumps(qc, indent=2))
print(profiles.to_string(index=False))

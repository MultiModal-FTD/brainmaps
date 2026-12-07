import os
import json
import numpy as np
import pandas as pd
from pathlib import Path

out = (
    Path(os.environ["ROOT"]) /
    "cellular_molecular/cortical_clock"
)

df = pd.read_csv(
    out / "cortical_clock_donor_profiles.tsv",
    sep="\t"
)

records = []
models = []

for region, group in df.groupby("region"):

    group = group.copy()

    controls = group[
        group["ad.disease.status"] == "C"
    ]

    x = controls.chronological_age.to_numpy()
    y = controls.methylation_age.to_numpy()

    assert len(x) >= 15
    assert np.std(x) > 0

    slope, intercept = np.polyfit(x, y, 1)

    group["expected_methylation_age"] = (
        intercept +
        slope * group.chronological_age
    )

    group["age_adjusted_methylation_residual"] = (
        group.methylation_age -
        group.expected_methylation_age
    )

    group["within_control_age_range"] = (
        group.chronological_age.between(
            x.min(), x.max()
        )
    )

    models.append({
        "region": region,
        "n_controls": len(controls),
        "intercept": intercept,
        "slope": slope,
        "control_age_min": x.min(),
        "control_age_max": x.max(),
        "control_age_correlation": np.corrcoef(x, y)[0,1]
    })

    records.append(group)

result = pd.concat(records, ignore_index=True)

result.to_csv(
    out / "cortical_clock_calibrated_donors.tsv",
    sep="\t", index=False
)

pd.DataFrame(models).to_csv(
    out / "cortical_clock_calibration_models.tsv",
    sep="\t", index=False
)

# Avoid extrapolation beyond the control age range.
valid = result[result.within_control_age_range]

summary = valid.groupby(
    ["region", "ad.disease.status"],
    as_index=False
).agg(
    n_donors=("subjectid", "nunique"),
    mean_adjusted_age_gap=(
        "age_adjusted_methylation_residual", "mean"
    ),
    sd_adjusted_age_gap=(
        "age_adjusted_methylation_residual", "std"
    )
)

summary.to_csv(
    out / "cortical_clock_adjusted_regional_profiles.tsv",
    sep="\t", index=False
)

qc = {
    "status": "PASS_CLOCK_CALIBRATION",
    "n_regions": len(models),
    "n_donor_region_records": len(result),
    "n_within_control_age_range": len(valid),
    "n_outside_control_age_range": len(result)-len(valid),
    "independent_validation": False,
    "atlas_projection": False
}

(out / "calibration_qc.json").write_text(
    json.dumps(qc, indent=2)
)

print(pd.DataFrame(models).to_string(index=False))
print(summary.to_string(index=False))
print(json.dumps(qc, indent=2))

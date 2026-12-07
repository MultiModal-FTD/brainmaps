import os
import json
import numpy as np
import pandas as pd
from pathlib import Path

root = Path(os.environ["ROOT"])

src = root / "sources/developmental_mri/myelin_lifespan/MGM/MGM"

out = root / "multiscale/developmental_myelin_native"
out.mkdir(parents=True, exist_ok=True)

records = []

for hemi, side in [("L", "left"), ("R", "right")]:

    f = src / "data/networks" / (
        f"lifespan_schaefer_median_myelin_{side}.csv"
    )

    x = pd.read_csv(f).sort_values("Age")

    age = x["Age"].to_numpy(float)**2 / 12.0

    assert np.isfinite(age).all()
    assert np.all(np.diff(age) > 0)

    grid = np.arange(5, 90.01, 0.5)
    grid = grid[(grid >= age.min()) & (grid <= age.max())]

    print(hemi, "SOURCE AGE RANGE:", age.min(), age.max())

    for network in x.columns.drop("Age"):

        y = x[network].to_numpy(float)

        assert np.isfinite(y).all()

        rate = np.gradient(y, age)

        values = np.interp(grid, age, y)
        rates = np.interp(grid, age, rate)

        for a, v, r in zip(grid, values, rates):

            records.append({
                "hemisphere": hemi,
                "network": network,
                "age_years": a,
                "myelin_sensitive_T1wT2w": v,
                "annual_T1wT2w_change": r,
                "spatial_resolution": "hemisphere_network",
                "source": str(f)
            })

df = pd.DataFrame(records)

assert df.groupby(["hemisphere", "network"]).ngroups == 14
assert np.isfinite(df.annual_T1wT2w_change).all()

df.to_csv(
    out / "network_lifespan_trajectories.tsv",
    sep="\t", index=False
)

qc = {
    "status": "PASS_MYELIN_NETWORK_TRAJECTORIES",
    "age_transform": "Age**2/12",
    "age_unit": "years",
    "derivative_unit": "T1w/T2w change per year",
    "n_hemisphere_networks": 14,
    "n_records": len(df),
    "age_min": float(df.age_years.min()),
    "age_max": float(df.age_years.max()),
    "atlas_projection": False
}

(out / "network_trajectories_qc.json").write_text(
    json.dumps(qc, indent=2)
)

print(json.dumps(qc, indent=2))

import os
import numpy as np
import pandas as pd
from pathlib import Path

root = Path(os.environ["ROOT"])

src = root / (
    "sources/developmental_mri/"
    "myelin_lifespan/MGM/MGM/data/networks"
)

out = root / "multiscale/developmental_myelin_native"
out.mkdir(exist_ok=True, parents=True)

records = []

for hemi in ["left", "right"]:
    p = src / f"lifespan_schaefer_median_myelin_{hemi}.csv"
    df = pd.read_csv(p).sort_values("Age")

    age = df.Age.to_numpy(dtype=float)

    assert np.isfinite(age).all()
    assert (np.diff(age) > 0).all()

    grid = np.arange(5,90.01,0.5)
    grid = grid[(grid >= age.min()) & (grid <= age.max())]

    for feature in df.columns.drop("Age"):
        y = df[feature].to_numpy(dtype=float)
        assert np.isfinite(y).all()

        rate = np.gradient(y, age)

        records.append(pd.DataFrame({
            "hemisphere": hemi,
            "network": feature,
            "age_years": grid,
            "myelin_sensitive_T1wT2w": np.interp(grid,age,y),
            "annual_T1wT2w_change": np.interp(grid,age,rate),
            "spatial_resolution": "hemisphere_network",
            "source": p.name
        }))

result = pd.concat(records, ignore_index=True)

result.to_csv(
    out/"network_lifespan_trajectories.tsv",
    sep="\t",index=False
)

print("PASS_MYELIN_NETWORK_TRAJECTORIES")
print("Records:",len(result))
print("Networks:",result.network.nunique())
print("Age range:",result.age_years.min(),
      result.age_years.max())

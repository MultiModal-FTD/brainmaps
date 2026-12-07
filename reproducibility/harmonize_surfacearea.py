import os
import re
import json
import numpy as np
import pandas as pd
from pathlib import Path

root = Path(os.environ["ROOT"])
base = root/"harmonization/surfacearea"
native = base/"native_predictions"

files = sorted(native.glob("*.tsv"))

assert len(files) == 150, f"Only {len(files)}/150 predictions"

df = pd.concat(
    [pd.read_csv(p, sep="\t") for p in files],
    ignore_index=True
)

assert len(df) == 51300
assert not df.duplicated(["phenotype","sex","age"]).any()
assert np.isfinite(df.median_area).all()
assert (df.median_area > 0).all()

def normalize(label):
    return re.sub(r"[^a-z0-9]", "", str(label).lower())

def phenotype_key(name):
    h, label = name.split("_", 1)
    assert h in ("lh", "rh")
    label = re.sub(r"_area$", "", label)
    return h[0].upper() + ":" + normalize(label)

df["key"] = df.phenotype.map(phenotype_key)

global_mask = df.phenotype.str.contains(
    "WhiteSurfArea", case=False
)

df[global_mask].to_csv(
    base/"hemispheric_trajectories.tsv",
    sep="\t", index=False
)

df = df[~global_mask].copy()

assert df.phenotype.nunique() == 148

for N in (116,416):

    w = pd.read_csv(
        base/f"atlas{N}_area_crosswalk.tsv",
        sep="\t"
    )

    w["key"] = (
        w.hemisphere + ":" +
        w.source_label.map(normalize)
    )

    missing = set(w.key) - set(df.key)
    unmatched = set(df.key) - set(w.key)

    print("Atlas", N)
    print("Missing anatomical matches:", missing)
    print("Unmatched phenotypes:", unmatched)

    assert not missing
    assert not unmatched

    assert df.groupby("key").phenotype.nunique().max() == 1

    joined = w.merge(df, on="key")

    joined["weighted_area"] = (
        joined.weight * joined.median_area
    )

    target = joined.groupby(
        ["hemisphere","target_label","sex","age"],
        as_index=False
    ).weighted_area.sum()

    target = target.rename(
        columns={"weighted_area":"surfacearea_estimate"}
    )

    target = target.sort_values(
        ["target_label","sex","age"]
    )

    assert target.target_label.nunique() == N-16
    assert len(target) == (N-16)*342

    trajectories = []
    summaries = []

    for (region, sex), g in target.groupby(
        ["target_label","sex"]
    ):

        g = g.sort_values("age").copy()

        age = g.age.to_numpy()
        area = g.surfacearea_estimate.to_numpy()

        rate = np.gradient(area, age)
        acceleration = np.gradient(rate, age)

        g["growth_rate"] = rate
        g["relative_growth_rate"] = 100*rate/area
        g["acceleration"] = acceleration

        trajectories.append(g)

        peak = int(np.argmax(area))
        growth = int(np.argmax(rate))
        decline = int(np.argmin(rate))

        summaries.append({
            "region":region,
            "sex":sex,
            "peak_area":float(area[peak]),
            "age_peak_area":(
                float(age[peak])
                if 0 < peak < len(age)-1 else np.nan
            ),
            "peak_at_boundary":peak in (0,len(age)-1),
            "maximum_growth_rate":float(rate[growth]),
            "age_maximum_growth":float(age[growth]),
            "minimum_growth_rate":float(rate[decline]),
            "age_minimum_growth":float(age[decline])
        })

    result = pd.concat(trajectories, ignore_index=True)

    dest = root/f"multiscale/atlas{N}_developmental_surfacearea"
    dest.mkdir(parents=True, exist_ok=True)

    result.to_csv(
        dest/"surfacearea_trajectories.tsv.gz",
        sep="\t", index=False
    )

    pd.DataFrame(summaries).to_csv(
        dest/"surfacearea_summary_features.tsv",
        sep="\t", index=False
    )

    report = {
        "status":"PASS_SURFACEAREA_HARMONIZATION",
        "atlas":N,
        "native_regions":148,
        "cortical_targets":N-16,
        "subcortical_targets_imputed":0,
        "n_trajectory_records":len(result),
        "age_min":float(result.age.min()),
        "age_max":float(result.age.max()),
        "sex_specific":True,
        "operator":"reference-area fractional redistribution",
        "measurement":"redistributed native normative medians"
    }

    (dest/"qc.json").write_text(
        json.dumps(report,indent=2)
    )

    print(json.dumps(report,indent=2))

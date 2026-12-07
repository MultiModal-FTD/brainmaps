import os
import numpy as np
import pandas as pd
from pathlib import Path

root = Path(os.environ["ROOT"])

for n in [116,416]:
    old = root/f"integration/atlas{n}_freeze_v1"
    new = root/f"integration/atlas{n}_freeze_v2_candidate"

    new.mkdir(parents=True, exist_ok=True)

    x = pd.read_csv(
        old/"biological_annotations.tsv.gz",
        sep="\t", index_col=0
    )

    if len(x) != n and len(x.columns) == n:
        x = x.T

    assert len(x) == n
    assert x.index.is_unique
    assert x.columns.is_unique

    t = pd.read_csv(
        root/f"multiscale/atlas{n}_developmental_surfacearea/"
             "surfacearea_trajectories.tsv.gz",
        sep="\t"
    )

    assert "target_label" in t.columns
    assert t.target_label.nunique() == n-16

    x.index = x.index.astype(str)
    t.target_label = t.target_label.astype(str)

    # Never assume that identical row counts imply
    # identical anatomical parcel ordering.
    assert set(t.target_label).issubset(set(x.index)), (
        "Explicit parcel-label crosswalk required", n
    )

    features = {}
    registry = []

    for sex, s in t.groupby("sex"):
        for age in [5,10,20,30,40,50,60,70,80,90]:
            a = s[s.age == age].set_index("target_label")
            assert a.index.is_unique

            for measure in [
                "median_area",
                "growth_rate",
                "relative_growth_rate"
            ]:
                if measure not in a:
                    continue

                name = f"surfacearea__{measure}__sex{sex}__age{age}"

                features[name] = a[measure].reindex(x.index)

                registry.append({
                    "annotation": name,
                    "source": "PCN lifespan surface-area models",
                    "measurement": measure,
                    "age": age,
                    "sex": sex,
                    "atlas": n,
                    "subcortical_imputation": False
                })

    assert features
    assert not set(features).intersection(x.columns)

    combined = pd.concat(
        [x, pd.DataFrame(features)], axis=1
    )

    assert combined.columns.is_unique
    assert len(combined) == n

    combined.to_csv(
        new/"biological_annotations.tsv.gz",
        sep="\t", compression="gzip"
    )

    pd.DataFrame(registry).to_csv(
        new/"surfacearea_annotation_dictionary.tsv",
        sep="\t", index=False
    )

    original = pd.read_csv(
        old/"annotation_dictionary.tsv", sep="\t"
    )

    original.to_csv(
        new/"original_annotation_dictionary.tsv",
        sep="\t", index=False
    )

    print(
        f"ATLAS{n}: {x.shape[1]} original features, "
        f"{len(features)} added, "
        f"{combined.shape[1]} total"
    )

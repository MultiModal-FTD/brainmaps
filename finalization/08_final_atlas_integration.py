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

    # Explicit Schaefer anatomical identifiers.
    base = Path(os.environ["BASE"])
    labels = (
        base / "atlases/schaefer/schaefer_2018"
        / f"Schaefer2018_{n-16}Parcels_17Networks_order.txt"
    )

    mapping = {}

    for line in labels.read_text().splitlines():
        fields = line.split()
        if len(fields) >= 2 and fields[0].isdigit():
            mapping[fields[1]] = fields[0]

    assert len(mapping) == n-16, (
        "Unexpected Schaefer label file", labels
    )

    assert len(set(mapping.values())) == n-16
    assert set(mapping.values()) == {
        str(i) for i in range(1, n-15)
    }

    def normalize(label):
        return str(label).strip().removeprefix("17Networks_")

    normalized = {
        normalize(k): v for k, v in mapping.items()
    }

    assert len(normalized) == n-16

    t["parcel_name"] = t.target_label
    t["target_label"] = t.parcel_name.map(
        lambda v: normalized.get(normalize(v))
    )

    assert t.target_label.notna().all(), (
        "Unmatched anatomical labels",
        t.loc[t.target_label.isna(),
              "parcel_name"].unique().tolist()
    )

    assert set(x.index) == {
        str(i) for i in range(1, n+1)
    }

    assert t.target_label.nunique() == n-16

    crosswalk = t[
        ["parcel_name", "target_label"]
    ].drop_duplicates()

    assert len(crosswalk) == n-16

    crosswalk.to_csv(
        new/"surfacearea_parcel_crosswalk.tsv",
        sep=chr(9), index=False
    )

    print("PASS_EXPLICIT_LABEL_MAPPING", n)

    features = {}
    registry = []

    for sex, s in t.groupby("sex"):
        for age in [5,10,20,30,40,50,60,70,80,90]:
            a = s[s.age == age].set_index("target_label")
            assert a.index.is_unique

            for measure in [
                "surfacearea_estimate",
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

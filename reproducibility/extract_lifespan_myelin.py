from pathlib import Path
import os
import pandas as pd
import numpy as np
import json

root = Path(os.environ["ROOT"])

src = root / "sources/developmental_mri/myelin_lifespan/MGM/MGM/data"

out = root / "multiscale/developmental_myelin_native"
out.mkdir(parents=True, exist_ok=True)

registry = []

for f in sorted(src.rglob("*.csv")):

    if "median" not in f.name.lower():
        continue

    df = pd.read_csv(f)

    if "Age" not in df.columns:
        continue

    age = pd.to_numeric(df["Age"], errors="coerce")

    rel = f.relative_to(src)

    target = out / rel.with_suffix(".tsv")
    target.parent.mkdir(parents=True, exist_ok=True)

    n_derivatives = 0

    if age.notna().all() and np.isfinite(age).all():

        age_type = "continuous"
        df["Age"] = age
        df = df.sort_values("Age").reset_index(drop=True)

        age_min = float(age.min())
        age_max = float(age.max())

        # Derive rates only from unique, ordered ages.
        if len(df) >= 3 and df["Age"].is_unique:

            rates = pd.DataFrame({"Age": df["Age"]})

            for col in df.columns:

                if col == "Age":
                    continue

                x = pd.to_numeric(df[col], errors="coerce")

                if not np.isfinite(x).all():
                    continue

                rates[col] = np.gradient(
                    x.to_numpy(dtype=float),
                    df["Age"].to_numpy(dtype=float)
                )

                n_derivatives += 1

            if n_derivatives:
                rates.to_csv(
                    target.with_name(
                        target.stem + "_rate_per_age_unit.tsv"
                    ),
                    sep="\t", index=False
                )

    else:

        age_type = "categorical_or_mixed"
        age_min = None
        age_max = None

    df.to_csv(target, sep="\t", index=False)

    registry.append({
        "source": str(rel),
        "output": str(target.relative_to(out)),
        "age_type": age_type,
        "n_rows": len(df),
        "n_features": len(df.columns)-1,
        "n_derived_features": n_derivatives,
        "age_min": age_min,
        "age_max": age_max,
        "spatial_resolution": "source_native"
    })

    print(
        "EXTRACTED", rel,
        age_type,
        "features:", len(df.columns)-1,
        "derivatives:", n_derivatives,
        flush=True
    )

assert registry

reg = pd.DataFrame(registry)

reg.to_csv(
    out/"source_registry.tsv",
    sep="\t", index=False
)

qc = {
    "status": "PASS_MYELIN_NATIVE_EXTRACTION",
    "n_files": len(reg),
    "n_continuous_files": int(
        (reg.age_type == "continuous").sum()
    ),
    "n_categorical_files": int(
        (reg.age_type == "categorical_or_mixed").sum()
    ),
    "n_derived_features": int(
        reg.n_derived_features.sum()
    ),
    "atlas_projection": False
}

(out/"qc.json").write_text(json.dumps(qc, indent=2))

print(json.dumps(qc, indent=2))

import os
import re
import numpy as np
import pandas as pd
from pathlib import Path

root = Path(os.environ["ROOT"])
out = root / "final_release"
out.mkdir(exist_ok=True)

def norm(s):
    return re.sub(r"[^a-z0-9]", "", str(s).lower())

receptors = {
    "VAChT": "VAChT",
    "alpha4beta2": "A4B2",
    "M1": "M1",
    "D1": "D1",
    "D2/D3": "D2",
    "DAT": "DAT",
    "5-HT1A": "5HT1a",
    "5-HT1B": "5HT1b",
    "5-HT2A": "5HT2a",
    "5-HT4": "5HT4",
    "5-HT6": "5HT6",
    "SERT": "5HTT",
    "NET": "NET",
    "GABA-A benzodiazepine sites": "GABAa",
    "mGluR5": "mGluR5",
    "NMDA-associated binding": "NMDA",
    "CB1": "CB1",
    "mu receptor": "MOR",
    "H3": "H3"
}

cognition = {
    "Language": "language",
    "Working memory": "working memory",
    "Episodic memory": "episodic memory",
    "Inhibition": "inhibition",
    "Attention": "attention",
    "Social cognition": "social cognition",
    "Semantic processing": "semantic processing",
    "Executive control": "executive control",
    "Emotion recognition": "emotion recognition",
    "Motor control": "motor control"
}

records = []

for n in (116, 416):

    dest = out / f"atlas{n}_approved_extensions"
    dest.mkdir(exist_ok=True)

    p = root / f"harmonization/atlas{n}/hansen_annotations.tsv"
    x = pd.read_csv(p, sep="\t")

    selected = {}

    for label, target in receptors.items():

        matches = [
            c for c in x.columns
            if norm(c) in {
                norm(target),
                norm(
                    "hansen_pet_GABAa-bz_flumazenil_hc16_norgaard"
                    if label == "GABA-A benzodiazepine sites"
                    else "hansen_aggregate_" + target
                )
            }
        ]

        status = "UNRESOLVED"
        count = 0

        if len(matches) == 1:
            v = pd.to_numeric(x[matches[0]], errors="coerce")
            count = int(np.isfinite(v).sum())

            if count > 0:
                selected[label] = v
                status = "EXTRACTED_SOURCE_REVIEW"

        records.append({
            "atlas": n,
            "category": "neurochemical_extension",
            "annotation": label + " | Hansen",
            "source_feature": ";".join(matches),
            "n_finite": count,
            "status": status
        })

    if selected:
        # Preserve source row identity and ordering.
        identifiers = [
            c for c in x.columns
            if norm(c) in {
                "parcel", "parcelid", "label", "unnamed0",
                "region", "regionid", "node", "nodeid"
            }
        ]

        y = pd.concat(
            [x[identifiers], pd.DataFrame(selected)],
            axis=1
        )

        y.to_csv(
            dest / "neurochemical_maps.tsv",
            sep="\t", index=False
        )

    for label in [
        "GABA-A alpha5-enriched binding",
        "kappa receptor"
    ]:
        records.append({
            "atlas": n,
            "category": "neurochemical_extension",
            "annotation": label + " | Hansen",
            "status": "SPECIFIC_SOURCE_REQUIRED",
            "n_finite": 0
        })

    p = (
        root / "multiscale/cognitive_native"
        / f"ns_scale{n-16}.tsv"
    )

    if not p.exists():
        for label in cognition:
            records.append({
                "atlas": n,
                "category": "cognitive_maps",
                "annotation": label,
                "status": "ATLAS_EXTRACTION_REQUIRED",
                "n_finite": 0
            })
        continue

    x = pd.read_csv(p, sep="\t")

    selected = {}

    for label, target in cognition.items():

        matches = [
            c for c in x.columns
            if norm(c) == norm(target)
        ]

        count = 0
        status = "UNRESOLVED"

        if len(matches) == 1:
            v = pd.to_numeric(x[matches[0]], errors="coerce")
            count = int(np.isfinite(v).sum())

            if count:
                selected[label] = v
                status = "EXTRACTED"

        records.append({
            "atlas": n,
            "category": "cognitive_maps",
            "annotation": label,
            "source_feature": ";".join(matches),
            "n_finite": count,
            "status": status
        })

    if selected:
        identifiers = [
            c for c in x.columns
            if norm(c) in {
                "parcel", "parcelid", "label", "unnamed0",
                "region", "regionid", "node", "nodeid"
            }
        ]

        pd.concat(
            [x[identifiers], pd.DataFrame(selected)],
            axis=1
        ).to_csv(
            dest / "cognitive_maps.tsv",
            sep="\t", index=False
        )

r = pd.DataFrame(records)

r.to_csv(
    out / "spatial_extension_coverage.tsv",
    sep="\t", index=False
)

print(r.to_string(index=False))

print("\n===== COVERAGE =====")
print(
    r.groupby(["atlas", "category", "status"])
    .size().to_string()
)

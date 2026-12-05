"""Spatial null models and cortical map associations."""

import re
from pathlib import Path

import numpy as np
import pandas as pd
import nibabel as nib
from scipy import spatial
from scipy.stats import rankdata

def norm_text(x) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(x).lower())

def hemi_code(x) -> str | None:
    s = str(x).strip().lower()
    if s in {"l", "lh", "left"} or s.startswith("left") or s.startswith("lh"):
        return "L"
    if s in {"r", "rh", "right"} or s.startswith("right") or s.startswith("rh"):
        return "R"
    return None

def load_sphere(path: Path):
    low = path.name.lower()
    if low.endswith(".gii"):
        dat = nib.load(str(path)).agg_data()
        if isinstance(dat, tuple):
            coords = np.asarray(dat[0], dtype=float)
        else:
            coords = np.asarray(dat, dtype=float)
        if coords.ndim != 2 or coords.shape[1] != 3:
            raise RuntimeError(f"Invalid GIFTI sphere coordinates: {path}")
        return coords
    coords, _faces = nib.freesurfer.read_geometry(str(path))
    return np.asarray(coords, dtype=float)

def load_parcellation(path: Path):
    low = path.name.lower()
    if low.endswith(".annot"):
        labels, _ctab, names = nib.freesurfer.read_annot(str(path), orig_ids=False)
        names = [x.decode(errors="replace") if isinstance(x, bytes) else str(x) for x in names]
        lab_to_name = {i: n for i, n in enumerate(names)}
        return np.asarray(labels, dtype=int), lab_to_name
    img = nib.load(str(path))
    vals = np.asarray(img.agg_data()).squeeze().astype(int)
    lab_to_name = {}
    try:
        for lab in img.labeltable.labels:
            lab_to_name[int(lab.key)] = str(lab.label)
    except Exception:
        pass
    return vals, lab_to_name

def clean_parcel_name(name: str, hemi: str):
    s = str(name).lower()
    s = re.sub(r"schaefer2018", "", s)
    s = re.sub(r"100parcels?", "", s)
    s = re.sub(r"17networks?", "", s)
    s = re.sub(r"\border\b", "", s)
    if hemi == "L":
        s = re.sub(r"(^|[_\-.])(?:lh|left)(?=[_\-.]|$)", r"\1", s)
    else:
        s = re.sub(r"(^|[_\-.])(?:rh|right)(?=[_\-.]|$)", r"\1", s)
    return re.sub(r"[^a-z0-9]", "", s)

def cortical_rows_by_hemi(atlas: pd.DataFrame):
    if "source" in atlas.columns:
        c = atlas[atlas["source"].astype(str).str.contains("schaefer", case=False, na=False)].copy()
    else:
        c = atlas.iloc[:100].copy()
    if len(c) != 100:
        c = atlas.iloc[:100].copy()

    if "hemisphere" in c.columns:
        h = c["hemisphere"].map(hemi_code)
    else:
        h = pd.Series([None] * len(c), index=c.index)

    if h.notna().sum() != 100:
        c = c.sort_values("roi").copy()
        h = pd.Series(["L"] * 50 + ["R"] * 50, index=c.index)

    c["hemi_code"] = h
    l = c[c["hemi_code"] == "L"].sort_values("roi")
    r = c[c["hemi_code"] == "R"].sort_values("roi")
    if len(l) != 50 or len(r) != 50:
        raise RuntimeError(f"Expected 50+50 cortical parcels, got L={len(l)}, R={len(r)}")
    return l, r

def parcel_centroids(sphere, labels, lab_to_name, atlas_hemi, hemi):
    if len(sphere) != len(labels):
        raise RuntimeError(
            f"{hemi}: sphere/parcellation vertex mismatch {len(sphere)} vs {len(labels)}"
        )

    usable = {}
    for lab in np.unique(labels):
        if lab < 0:
            continue
        name = lab_to_name.get(int(lab), str(lab))
        n = norm_text(name)
        if any(x in n for x in ["unknown", "medialwall", "background"]):
            continue
        usable[int(lab)] = name

    target = atlas_hemi.sort_values("roi")
    target_names = target["label"].astype(str).tolist()

    mapping = {}
    if lab_to_name:
        norm_lab = {
            lab: clean_parcel_name(name, hemi)
            for lab, name in usable.items()
        }
        for tname in target_names:
            tn = clean_parcel_name(tname, hemi)
            exact = [lab for lab, nn in norm_lab.items() if nn == tn]
            if len(exact) != 1:
                fuzzy = [lab for lab, nn in norm_lab.items()
                         if nn.endswith(tn) or tn.endswith(nn)]
                exact = fuzzy
            if len(exact) == 1:
                mapping[tname] = exact[0]

    if len(mapping) != 50:
        # Safe fallback only when there are exactly 50 non-background labels:
        # use numeric label order and retain a QC flag.
        vals = sorted(usable)
        if len(vals) != 50:
            missing = [x for x in target_names if x not in mapping]
            raise RuntimeError(
                f"{hemi}: could not map atlas names to surface labels; "
                f"mapped={len(mapping)}, usable_surface_labels={len(vals)}, "
                f"first_missing={missing[:10]}"
            )
        mapping = {t: lab for t, lab in zip(target_names, vals)}
        mapping_mode = "numeric_label_order_fallback"
    else:
        mapping_mode = "label_name_match"

    coords = []
    qc = []
    for _, row in target.iterrows():
        tname = str(row["label"])
        lab = mapping[tname]
        mask = labels == lab
        if not mask.any():
            raise RuntimeError(f"{hemi}: no vertices for parcel {tname} / label {lab}")
        avg = sphere[mask].mean(axis=0)
        # Match neuromaps get_parcel_centroids(method='surface'):
        # snap the arithmetic mean to the nearest surface vertex.
        nearest = np.argmin(np.sum((sphere - avg[None, :]) ** 2, axis=1))
        xyz = sphere[nearest].astype(float)
        coords.append(xyz)
        qc.append({
            "roi": int(row["roi"]),
            "label": tname,
            "hemisphere": hemi,
            "surface_label": int(lab),
            "surface_label_name": usable.get(lab, str(lab)),
            "n_vertices": int(mask.sum()),
            "mapping_mode": mapping_mode,
            "x": float(xyz[0]), "y": float(xyz[1]), "z": float(xyz[2]),
        })
    return np.vstack(coords), qc

def gen_rotation(rs):
    reflect = np.array([[-1., 0., 0.], [0., 1., 0.], [0., 0., 1.]])
    rotate_l, temp = np.linalg.qr(rs.normal(size=(3, 3)))
    rotate_l = rotate_l @ np.diag(np.sign(np.diag(temp)))
    if np.linalg.det(rotate_l) < 0:
        rotate_l[:, 0] = -rotate_l[:, 0]
    rotate_r = reflect @ rotate_l @ reflect
    return rotate_l, rotate_r

def vasa_spins(coords, hemiid, n_rotate, seed):
    rs = np.random.RandomState(seed)
    coords = np.asarray(coords, float)
    hemiid = np.asarray(hemiid, np.int8)
    inds = np.arange(len(coords), dtype=int)
    spins = np.zeros((len(coords), n_rotate), dtype=np.int32)
    seen = set()

    for n in range(n_rotate):
        accepted = False
        for _attempt in range(500):
            resampled = np.zeros(len(coords), dtype=np.int32)
            for h, rot in enumerate(gen_rotation(rs)):
                hinds = hemiid == h
                coor = coords[hinds]
                dist = spatial.distance_matrix(coor, coor @ rot)

                # Váša et al. / neuromaps "min of max" iterative reassignment:
                col = np.zeros(len(coor), dtype=np.int32)
                for _ in range(len(dist)):
                    row = dist.min(axis=1).argmax()
                    col[row] = dist[row].argmin()
                    dist[row] = -np.inf
                    dist[:, col[row]] = np.inf

                resampled[hinds] = inds[hinds][col]

            key = resampled.tobytes()
            if np.array_equal(resampled, inds) or key in seen:
                continue
            seen.add(key)
            spins[:, n] = resampled
            accepted = True
            break
        if not accepted:
            raise RuntimeError(f"Could not generate unique Váša permutation {n+1}")
        if (n + 1) % 500 == 0:
            print(f"Generated {n+1}/{n_rotate} unique Váša spins", flush=True)

    return spins

def _vector_corr_with_spins_full(x, y, spins):
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    if len(x) != len(y) or len(x) not in (50, 100):
        raise ValueError(
            "Spin inference requires matching 50- or 100-parcel vectors."
        )
    spins = np.asarray(spins)
    if spins.ndim != 2 or spins.shape[0] != len(x):
        raise ValueError("Spin dimensions do not match parcel coverage.")
    if spins.size == 0 or spins.min() < 0 or spins.max() >= len(x):
        raise ValueError("Invalid spatial permutation indices.")
    if not (np.isfinite(x).all() and np.isfinite(y).all()):
        return None

    xr = rankdata(x, method="average")
    yr = rankdata(y, method="average")
    xrz = (xr - xr.mean()) / xr.std(ddof=0)
    yrz = (yr - yr.mean()) / yr.std(ddof=0)
    obs_s = float(np.mean(xrz * yrz))
    null_s = np.mean(xrz[spins] * yrz[:, None], axis=0)

    xz = (x - x.mean()) / x.std(ddof=0)
    yz = (y - y.mean()) / y.std(ddof=0)
    obs_p = float(np.mean(xz * yz))
    null_p = np.mean(xz[spins] * yz[:, None], axis=0)

    ps = float((1 + np.sum(np.abs(null_s) >= abs(obs_s))) / (len(null_s) + 1))
    pp = float((1 + np.sum(np.abs(null_p) >= abs(obs_p))) / (len(null_p) + 1))

    ssd = float(null_s.std(ddof=1))
    psd = float(null_p.std(ddof=1))
    return {
        "rho_spearman": obs_s,
        "p_vasa_spearman": ps,
        "null_mean_spearman": float(null_s.mean()),
        "null_sd_spearman": ssd,
        "z_vasa_spearman": float((obs_s - null_s.mean()) / ssd) if ssd > 0 else np.nan,
        "r_pearson": obs_p,
        "p_vasa_pearson": pp,
        "null_mean_pearson": float(null_p.mean()),
        "null_sd_pearson": psd,
        "z_vasa_pearson": float((obs_p - null_p.mean()) / psd) if psd > 0 else np.nan,
    }

def vector_corr_with_spins(
    x,
    y,
    spins,
):
    """
    Standard path: all 100 cortical parcels.

    Partial-coverage path: permit one complete hemisphere only.
    Váša permutations are hemisphere-preserving, so the matching
    50-row spin block is remapped to local indices 0..49 and passed
    through the unchanged full-correlation implementation.
    """

    x = np.asarray(
        x,
        dtype=float,
    )

    y = np.asarray(
        y,
        dtype=float,
    )

    spins = np.asarray(
        spins,
        dtype=np.int32,
    )

    if (
        x.ndim != 1
        or y.ndim != 1
        or x.size != y.size
        or spins.ndim != 2
        or spins.shape[0] != x.size
    ):
        return None

    good = (
        np.isfinite(x)
        & np.isfinite(y)
    )

    # Ordinary 100-parcel BrainMaps.
    if good.all():
        return _vector_corr_with_spins_full(
            x,
            y,
            spins,
        )

    # Right hemisphere only: parcels 51-100.
    if (
        x.size == 100
        and not good[:50].any()
        and good[50:].all()
    ):

        subspins = (
            spins[50:, :]
            - 50
        )

        if (
            subspins.min() < 0
            or subspins.max() >= 50
        ):
            raise RuntimeError(
                "Right-hemisphere Váša spins "
                "cross hemisphere boundary"
            )

        return _vector_corr_with_spins_full(
            x[50:],
            y[50:],
            subspins,
        )

    # Left-only support is implemented symmetrically
    # for provenance completeness.
    if (
        x.size == 100
        and good[:50].all()
        and not good[50:].any()
    ):

        subspins = spins[:50, :]

        if (
            subspins.min() < 0
            or subspins.max() >= 50
        ):
            raise RuntimeError(
                "Left-hemisphere Váša spins "
                "cross hemisphere boundary"
            )

        return _vector_corr_with_spins_full(
            x[:50],
            y[:50],
            subspins,
        )

    # Arbitrary missingness is not silently accepted.
    return None

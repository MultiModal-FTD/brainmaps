

# DONOR_BALANCED_ATAC_AGGREGATION

def aggregate_regional_atac():
    import argparse
    import json
    import numpy as np
    import pandas as pd
    from pathlib import Path

    ap = argparse.ArgumentParser()
    ap.add_argument("--aggregate-atac",action="store_true")
    ap.add_argument("--root",type=Path,required=True)
    args = ap.parse_args()

    root = args.root
    ref = root/"sources/epigenomics/reference"

    meta = pd.read_csv(
        ref/"atac_sample_metadata.tsv",sep="\t"
    )

    genes = pd.read_csv(
        ref/"gene_coordinates_grch37.tsv",sep="\t"
    )

    source = (
        root/"cellular_molecular"
        /"genome_wide_epigenomics/atac"
    )

    out = (
        root/"cellular_molecular"
        /"genome_wide_epigenomics/atac_regional"
    )
    out.mkdir(parents=True,exist_ok=True)

    metrics = [
        "promoter_mean",
        "promoter_coverage",
        "gene_body_mean",
        "gene_body_coverage"
    ]

    assert len(meta) == 115
    assert genes.gene_id.is_unique

    registry = []

    for (region,cell), group in meta.groupby(
        ["region_code","cell_type_code"]
    ):
        tables = []

        for row in group.itertuples(index=False):
            stem = Path(row.track).stem
            f = source/(stem+".tsv.gz")
            qc = source/(stem+".json")

            assert f.exists(), f
            assert qc.exists(), qc
            assert json.loads(qc.read_text())["status"] == "PASS"

            d = pd.read_csv(
                f,sep="\t",
                usecols=["gene_id"]+metrics
            )

            assert len(d) == len(genes)
            assert d.gene_id.is_unique
            assert set(d.gene_id) == set(genes.gene_id)

            d["donor"] = row.donor_code
            tables.append(d)

        raw = pd.concat(tables,ignore_index=True)

        donor = raw.groupby(
            ["gene_id","donor"]
        )[metrics].mean().reset_index()

        agg = donor.groupby("gene_id")[metrics].agg(
            ["mean","std","count"]
        )

        agg.columns = [
            f"{metric}_{stat}"
            for metric,stat in agg.columns
        ]

        agg = agg.reset_index()

        result = genes[
            ["gene_id","gene_name","gene_type"]
        ].merge(
            agg,on="gene_id",
            how="left",validate="one_to_one"
        )

        result["region_code"] = region
        result["cell_type_code"] = cell
        result["n_source_samples"] = len(group)
        result["n_source_donors"] = (
            group.donor_code.nunique()
        )

        name = f"ATAC_{region}_{cell}"

        dest = out/(name+".tsv.gz")
        tmp = out/(name+".tmp.tsv.gz")

        result.to_csv(
            tmp,sep="\t",index=False,
            compression="gzip"
        )
        tmp.replace(dest)

        registry.append({
            "profile":name,
            "region":region,
            "cell_type":cell,
            "n_genes":len(result),
            "n_samples":len(group),
            "n_donors":group.donor_code.nunique(),
            "n_genes_promoter_multidonor":int(
                (result.promoter_mean_count>=2).sum()
            ),
            "n_genes_body_multidonor":int(
                (result.gene_body_mean_count>=2).sum()
            ),
            "space":"native_anatomical",
            "file":dest.name
        })

        print("PASS:",name,flush=True)

    reg = pd.DataFrame(registry)

    reg.to_csv(
        out/"regional_registry.tsv",
        sep="\t",index=False
    )

    qc = {
        "status":"PASS_REGIONAL_ATAC_AGGREGATION",
        "n_source_tracks":len(meta),
        "n_regional_profiles":len(reg),
        "n_genes":len(genes),
        "aggregation":"within-donor mean, then equal-weight donor mean",
        "missing_values":"preserved",
        "spatial_space":"native anatomical regions"
    }

    (out/"aggregation_qc.json").write_text(
        json.dumps(qc,indent=2)
    )

    print(json.dumps(qc,indent=2))


if __name__ == "__main__" and "--aggregate-atac" in __import__("sys").argv:
    aggregate_regional_atac()
    raise SystemExit(0)




# GENOME_WIDE_HISTONE_EXTRACTION

def extract_genome_wide_histones():
    import argparse
    import json
    import gzip
    import numpy as np
    import pandas as pd
    from pathlib import Path

    ap = argparse.ArgumentParser()
    ap.add_argument("--histone-extended", action="store_true")
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--index", type=int, required=True)
    args = ap.parse_args()

    root = args.root
    ref = root / "sources/epigenomics/reference"
    source = root / "sources/epigenomics/roadmap"

    genes = pd.read_csv(
        ref / "gene_coordinates_grch37.tsv",
        sep="\t"
    )

    assert len(genes) == 57783
    assert genes.gene_id.is_unique

    tracks = sorted(source.rglob("*.broadPeak.gz"))
    assert len(tracks) == 21, len(tracks)

    track = tracks[args.index]
    sample, mark = track.name.split(".broadPeak")[0].split("-", 1)

    out = (
        root / "cellular_molecular"
        / "genome_wide_epigenomics/histone"
    )
    out.mkdir(parents=True, exist_ok=True)

    peaks = pd.read_csv(
        track, sep="\t", header=None,
        compression="gzip"
    )

    assert peaks.shape[1] == 9

    peaks.columns = [
        "chrom", "start", "end", "name",
        "score", "strand", "signal",
        "pvalue", "qvalue"
    ]

    assert (peaks.start >= 0).all()
    assert (peaks.end > peaks.start).all()
    assert np.isfinite(peaks.signal).all()
    assert (peaks.signal >= 0).all()

    genes = genes.copy()
    genes["epigenome_id"] = sample
    genes["histone_mark"] = mark

    chrom_col = next(
        c for c in ["chrom", "chromosome", "chr"]
        if c in genes.columns
    )

    for label, start_col, end_col in [
        ("promoter", "promoter_start", "promoter_end"),
        ("gene_body", "gene_start", "gene_end")
    ]:
        coverage = np.zeros(len(genes))
        count = np.zeros(len(genes), dtype=int)
        signal = np.full(len(genes), np.nan)

        for chrom, g in genes.groupby(chrom_col):
            chrom = str(chrom)
            if not chrom.startswith("chr"):
                chrom = "chr" + chrom

            q = peaks.loc[
                peaks.chrom == chrom
            ].sort_values("start")

            if q.empty:
                continue

            ps = q.start.to_numpy()
            pe = q.end.to_numpy()
            pv = q.signal.to_numpy()

            max_end = np.maximum.accumulate(pe)

            for idx, a, b in zip(
                g.index, g[start_col], g[end_col]
            ):
                lo = np.searchsorted(
                    max_end, a, side="right"
                )
                hi = np.searchsorted(
                    ps, b, side="left"
                )

                if hi <= lo:
                    continue

                s = np.maximum(ps[lo:hi], a)
                e = np.minimum(pe[lo:hi], b)
                w = np.maximum(e-s, 0)
                valid = w > 0

                if not valid.any():
                    continue

                count[idx] = int(valid.sum())

                signal[idx] = np.average(
                    pv[lo:hi][valid],
                    weights=w[valid]
                )

                intervals = sorted(
                    zip(s[valid], e[valid])
                )

                left, right = intervals[0]
                covered = 0

                for x, y in intervals[1:]:
                    if x <= right:
                        right = max(right, y)
                    else:
                        covered += right-left
                        left, right = x, y

                covered += right-left
                coverage[idx] = covered / (b-a)

        genes[label+"_peak_coverage"] = coverage
        genes[label+"_peak_count"] = count
        genes[label+"_peak_signal"] = signal

        assert np.all((coverage >= 0) & (coverage <= 1))

    name = f"{sample}_{mark}"
    dest = out / f"{name}.tsv.gz"
    tmp = out / f"{name}.tmp.tsv.gz"

    genes.to_csv(
        tmp, sep="\t", index=False,
        compression="gzip"
    )
    tmp.replace(dest)

    qc = {
        "status": "PASS_HISTONE_GENE_EXTRACTION",
        "source": str(track),
        "assembly": "GRCh37",
        "epigenome_id": sample,
        "histone_mark": mark,
        "n_genes": len(genes),
        "n_peaks": len(peaks),
        "n_promoter_overlap": int(
            (genes.promoter_peak_count > 0).sum()
        ),
        "n_gene_body_overlap": int(
            (genes.gene_body_peak_count > 0).sum()
        )
    }

    assert qc["n_promoter_overlap"] > 0
    assert qc["n_gene_body_overlap"] > 0

    (out / f"{name}.json").write_text(
        json.dumps(qc, indent=2)
    )

    print(json.dumps(qc, indent=2), flush=True)


if __name__ == "__main__" and "--histone-extended" in __import__("sys").argv:
    extract_genome_wide_histones()
    raise SystemExit(0)




# GENOME_WIDE_EPIGENOMIC_EXTRACTION

def extract_genome_wide_epigenomics():
    import argparse
    import os
    import re
    import json
    import gzip
    import numpy as np
    import pandas as pd
    import pyBigWig
    from pathlib import Path

    ap = argparse.ArgumentParser()
    ap.add_argument("--genome-wide-epigenomics",
                    action="store_true")
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--assay",
                    choices=["atac", "methylation"],
                    required=True)
    ap.add_argument("--index", type=int, required=True)
    args = ap.parse_args()

    source = args.root / "sources/epigenomics"

    genes = pd.read_csv(
        source / "reference/gene_coordinates_grch37.tsv",
        sep="\t"
    )

    assert len(genes) == 57783
    assert genes.gene_id.is_unique

    if args.assay == "atac":
        tracks = sorted(
            p for p in source.rglob("GSM*.bw")
            if re.match(
                r"GSM\d+_\d+_[NG]_[A-Z]+_.*\.bw$",
                p.name
            )
        )
        assert len(tracks) == 115, len(tracks)
    else:
        tracks = sorted(
            list((source/"methylation").rglob("*.bigwig"))
            + list((source/"hydroxymethylation").rglob("*.bw"))
        )
        assert len(tracks) == 10

    track = tracks[args.index]

    out = (
        args.root / "cellular_molecular"
        / "genome_wide_epigenomics" / args.assay
    )
    out.mkdir(parents=True, exist_ok=True)

    target = out / (track.stem + ".tsv.gz")
    qcfile = out / (track.stem + ".json")

    if target.exists() and qcfile.exists():
        qc = json.loads(qcfile.read_text())
        if qc.get("status") == "PASS":
            print("Already completed:", track.name)
            return

    print("Processing:", track.name, flush=True)

    df = genes.copy()
    df["source_track"] = track.name

    if args.assay == "atac":
        m = re.match(
            r"(GSM\d+)_(\d+)_([NG])_([A-Z]+)_",
            track.name
        )
        df["sample"] = m.group(1)
        df["donor"] = m.group(2)
        df["cell_type_code"] = m.group(3)
        df["region_code"] = m.group(4)
        df["measurement"] = "ATAC_signal"
    elif "RRBS" in track.name:
        df["measurement"] = "RRBS_fractional_methylation"
    elif "WGBS" in track.name:
        df["measurement"] = "WGBS_fractional_methylation"
    else:
        df["measurement"] = "hydroxymethylation_signal"

    for label in ("promoter", "gene_body"):
        df[label+"_mean"] = np.nan
        df[label+"_coverage"] = np.nan

    with pyBigWig.open(str(track)) as bw:
        chroms = bw.chroms()

        assert chroms["chr1"] == 249250621
        assert chroms["chr2"] == 243199373

        for i, g in enumerate(genes.itertuples(index=False)):
            chrom = g.chrom

            if chrom not in chroms:
                continue

            intervals = {
                "promoter": (
                    g.promoter_start, g.promoter_end
                ),
                "gene_body": (
                    g.gene_start, g.gene_end
                )
            }

            for label, (start, end) in intervals.items():
                start = max(0, int(start))
                end = min(int(end), chroms[chrom])

                if end <= start:
                    continue

                mean = bw.stats(
                    chrom, start, end,
                    type="mean", exact=True
                )[0]

                coverage = bw.stats(
                    chrom, start, end,
                    type="coverage", exact=True
                )[0]

                df.at[i, label+"_mean"] = (
                    np.nan if mean is None else mean
                )
                df.at[i, label+"_coverage"] = (
                    0.0 if coverage is None else coverage
                )

            if (i+1) % 5000 == 0:
                print(
                    f"{track.name}: {i+1}/{len(genes)}",
                    flush=True
                )

    for label in ("promoter", "gene_body"):
        values = df[label+"_mean"].dropna()
        assert np.isfinite(values).all()
        if df.measurement.iloc[0] != "hydroxymethylation_signal":
            assert (values >= 0).all()

        if "fractional_methylation" in df.measurement.iloc[0]:
            assert (values <= 1.000001).all()

    qc = {
        "status": "PASS",
        "source_track": str(track),
        "genome": "GRCh37",
        "measurement": df.measurement.iloc[0],
        "n_genes": len(df),
        "n_promoter_measured": int(
            df.promoter_mean.notna().sum()
        ),
        "n_gene_body_measured": int(
            df.gene_body_mean.notna().sum()
        ),
        "promoter_definition": "gene-boundary TSS +/- 2000 bp",
        "missing_values": "NaN; no zero imputation",
        "signal_mean": "covered bases only",
        "signed_signal": bool(
            df.measurement.iloc[0] == "hydroxymethylation_signal"
        )
    }

    assert qc["n_promoter_measured"] > 0
    assert qc["n_gene_body_measured"] > 0

    tmp = target.with_name(target.name + ".tmp")

    df.to_csv(
        tmp, sep="\t", index=False,
        compression="gzip"
    )

    os.replace(tmp, target)

    qtmp = qcfile.with_suffix(".json.tmp")
    qtmp.write_text(json.dumps(qc, indent=2))
    os.replace(qtmp, qcfile)

    print(json.dumps(qc, indent=2))
    print("PASS_GENOME_WIDE_EPIGENOMICS")


if (
    __name__ == "__main__"
    and "--genome-wide-epigenomics"
    in __import__("sys").argv
):
    extract_genome_wide_epigenomics()
    raise SystemExit(0)




# DIRECT_METHYLATION_EXTRACTION
def extract_methylation():
    import argparse
    import json
    import hashlib
    from pathlib import Path
    import pandas as pd
    import pyBigWig

    ap = argparse.ArgumentParser()
    ap.add_argument("--methylation",action="store_true")
    ap.add_argument("--root",required=True)
    args = ap.parse_args()

    root = Path(args.root)
    source = root/"sources/epigenomics"
    out = root/"cellular_molecular/methylation_native"
    out.mkdir(parents=True,exist_ok=True)

    files = sorted(
        p for family in ["methylation","hydroxymethylation"]
        for p in (source/family).rglob("*")
        if p.suffix.lower() in [".bw",".bigwig"]
    )

    assert files,"No methylation tracks"

    registry = []
    summaries = []

    for f in files:
        rel = str(f.relative_to(source))
        digest = hashlib.sha256()

        with f.open("rb") as stream:
            for chunk in iter(lambda:stream.read(2**20),b""):
                digest.update(chunk)

        bw = pyBigWig.open(str(f))
        assert bw.isBigWig(),rel

        header = bw.header()
        measurement = (
            "5hmC" if "hydroxymethylation" in rel
            else "bisulfite_detected_methylation"
        )

        registry.append({
            "source_file":rel,
            "measurement":measurement,
            "bytes":f.stat().st_size,
            "sha256":digest.hexdigest(),
            "min_signal":header["minVal"],
            "max_signal":header["maxVal"],
            "covered_bases":header["nBasesCovered"]
        })

        for chrom,length in bw.chroms().items():
            summaries.append({
                "source_file":rel,
                "measurement":measurement,
                "chromosome":chrom,
                "chromosome_length":length,
                "mean_signal":bw.stats(
                    chrom,0,length,type="mean",exact=True
                )[0],
                "coverage":bw.stats(
                    chrom,0,length,type="coverage",exact=True
                )[0]
            })

        bw.close()
        print("PASS:",rel,flush=True)

    pd.DataFrame(registry).to_csv(
        out/"source_registry.tsv",sep="\t",index=False
    )

    pd.DataFrame(summaries).to_csv(
        out/"chromosome_signal_summary.tsv",
        sep="\t",index=False
    )

    qc = {
        "status":"PASS_NATIVE_METHYLATION_TRACK_EXTRACTION",
        "n_tracks":len(registry),
        "spatial_status":"NATIVE_TISSUE_ANATOMY",
        "cross_assay_comparability":"not established",
        "schaefer_projection":False
    }

    (out/"extraction_qc.json").write_text(
        json.dumps(qc,indent=2)
    )

    print(json.dumps(qc,indent=2))


if __name__ == "__main__":
    import sys
    if "--methylation" in sys.argv:
        extract_methylation()
        raise SystemExit(0)



# ATAC_NATIVE_EXTRACTION
def extract_atac():
    import argparse
    import json
    import re
    from pathlib import Path
    import numpy as np
    import pandas as pd

    parser = argparse.ArgumentParser()
    parser.add_argument("--atac", action="store_true")
    parser.add_argument("--root", required=True)
    args = parser.parse_args()

    root = Path(args.root)

    source = (
        root / "sources/epigenomics/geo/GSE96614"
        / "GSE96614_flow_sorted_brain.ATAC-seq_counts.txt.gz"
    )

    out = root / "cellular_molecular/atac_native"
    out.mkdir(parents=True, exist_ok=True)

    with source.open("rb") as f:
        compression = "gzip" if f.read(2)==b"\x1f\x8b" else None

    x = pd.read_csv(
        source, sep="\t", compression=compression
    )

    coordinates = ["seqnames", "start", "end"]
    assert set(coordinates).issubset(x.columns)

    samples = [c for c in x.columns if c not in coordinates]

    metadata = []

    for sample in samples:
        m = re.fullmatch(
            r"(\d+)-([^-]+)-(pos|neg)\.rep(\d+)",
            sample
        )
        assert m, sample

        donor, region, status, replicate = m.groups()

        metadata.append({
            "sample": sample,
            "donor": donor,
            "region": region,
            "NeuN": status,
            "replicate": int(replicate)
        })

    meta = pd.DataFrame(metadata)

    counts = x[samples].apply(pd.to_numeric, errors="raise")
    assert np.isfinite(counts.to_numpy()).all()
    assert (counts >= 0).all().all()

    library = counts.sum(axis=0)
    assert (library > 0).all()

    cpm = counts.div(library, axis=1)*1e6
    logcpm = np.log2(cpm+1)

    meta["total_peak_counts"] = meta["sample"].map(library)
    meta["detected_peaks"] = meta["sample"].map(
        (counts > 0).sum(axis=0)
    )

    donor_profiles = {}

    for keys, g in meta.groupby(["region","NeuN","donor"]):
        donor_profiles[keys] = logcpm[g["sample"]].mean(axis=1)

    donor_profiles = pd.DataFrame(donor_profiles)
    donor_profiles.columns = pd.MultiIndex.from_tuples(
        donor_profiles.columns,
        names=["region","NeuN","donor"]
    )

    regional = {}
    registry = []

    for keys, g in meta.groupby(["region","NeuN"]):
        region, status = keys

        cols = [
            c for c in donor_profiles.columns
            if c[:2] == keys
        ]

        label = f"{region}__NeuN_{status}"

        regional[label] = donor_profiles[cols].mean(axis=1)

        registry.append({
            "annotation": label,
            "region": region,
            "NeuN": status,
            "n_donors": g.donor.nunique(),
            "n_samples": len(g),
            "measurement": "ATAC-seq log2(CPM+1)",
            "aggregation": "donor-equal mean"
        })

    regional = pd.DataFrame(regional)

    pd.concat([x[coordinates],counts],axis=1).to_csv(
        out/"peak_counts.tsv.gz",sep="\t",index=False
    )

    pd.concat([x[coordinates],regional],axis=1).to_csv(
        out/"regional_peak_accessibility.tsv.gz",
        sep="\t",index=False
    )

    donor_profiles.columns = [
        "__".join(c) for c in donor_profiles.columns
    ]

    pd.concat([x[coordinates],donor_profiles],axis=1).to_csv(
        out/"donor_peak_accessibility.tsv.gz",
        sep="\t",index=False
    )

    meta.to_csv(
        out/"sample_metadata.tsv",sep="\t",index=False
    )

    pd.DataFrame(registry).to_csv(
        out/"annotation_registry.tsv",sep="\t",index=False
    )

    qc = {
        "status": "PASS_ATAC_NATIVE_EXTRACTION",
        "source": "GSE96614",
        "n_peaks": len(x),
        "n_samples": len(samples),
        "n_donors": meta.donor.nunique(),
        "regions": sorted(meta.region.unique().tolist()),
        "regional_celltype_profiles": len(regional.columns),
        "spatial_status": "NATIVE_TISSUE_ANATOMY",
        "schaefer_projection": False
    }

    (out/"extraction_qc.json").write_text(
        json.dumps(qc,indent=2)
    )

    print(json.dumps(qc,indent=2))


if __name__ == "__main__":
    import sys
    if "--atac" in sys.argv:
        extract_atac()
        raise SystemExit(0)



# ROADMAP_EPIGENOMIC_EXTRACTION
def extract_roadmap():
    import argparse
    import json
    import hashlib
    from pathlib import Path

    import numpy as np
    import pandas as pd

    parser = argparse.ArgumentParser()
    parser.add_argument("--roadmap", action="store_true")
    parser.add_argument("--root", required=True)
    args = parser.parse_args()

    root = Path(args.root)
    source = root / "sources/epigenomics/roadmap"
    out = root / "cellular_molecular/roadmap_native"
    out.mkdir(parents=True, exist_ok=True)

    regions = {
        "E067": "angular_gyrus",
        "E068": "anterior_caudate",
        "E069": "cingulate_gyrus",
        "E071": "hippocampus",
        "E072": "inferior_temporal_lobe",
        "E073": "dorsolateral_prefrontal_cortex",
        "E074": "substantia_nigra"
    }

    markers = ["H3K27ac", "H3K4me3", "H3K27me3"]

    columns = [
        "chrom", "start", "end", "name",
        "score", "strand", "signal",
        "pvalue", "qvalue"
    ]

    records = []
    inventory = []

    for sample, region in regions.items():
        for marker in markers:
            f = source / f"{sample}-{marker}.broadPeak.gz"

            assert f.is_file(), f

            x = pd.read_csv(
                f, sep="\t", header=None,
                names=columns, compression="gzip"
            )

            assert len(x) > 0
            assert (x.start >= 0).all()
            assert (x.end > x.start).all()
            assert np.isfinite(x.signal).all()

            widths = x.end - x.start

            # Merge overlapping genomic intervals.
            coverage = 0

            for chrom, g in x.groupby("chrom"):
                g = g.sort_values(["start", "end"])
                left = right = None

                for a, b in zip(g.start, g.end):
                    if left is None:
                        left, right = a, b
                    elif a <= right:
                        right = max(right, b)
                    else:
                        coverage += right - left
                        left, right = a, b

                if left is not None:
                    coverage += right - left

            records.append({
                "sample": sample,
                "region": region,
                "marker": marker,
                "peak_count": len(x),
                "genomic_coverage_bp": coverage,
                "median_peak_width_bp": float(widths.median()),
                "median_peak_signal": float(x.signal.median()),
                "length_weighted_peak_signal": float(
                    np.average(x.signal, weights=widths)
                )
            })

            inventory.append({
                "sample": sample,
                "region": region,
                "marker": marker,
                "filename": f.name,
                "bytes": f.stat().st_size,
                "sha256": hashlib.sha256(
                    f.read_bytes()
                ).hexdigest(),
                "source_url":
                    "https://egg2.wustl.edu/roadmap/data/"
                    "byFileType/peaks/consolidated/broadPeak/"
                    + f.name
            })

    df = pd.DataFrame(records)

    df.to_csv(
        out / "histone_features_long.tsv",
        sep="\t", index=False
    )

    features = [
        "peak_count",
        "genomic_coverage_bp",
        "median_peak_width_bp",
        "median_peak_signal",
        "length_weighted_peak_signal"
    ]

    wide = df.pivot(
        index="region",
        columns="marker",
        values=features
    )

    wide.columns = [
        f"{marker}__{feature}"
        for feature, marker in wide.columns
    ]

    wide.to_csv(
        out / "histone_annotations.tsv",
        sep="\t"
    )

    pd.DataFrame(inventory).to_csv(
        out / "source_inventory.tsv",
        sep="\t", index=False
    )

    qc = {
        "status": "PASS_ROADMAP_NATIVE_EXTRACTION",
        "n_files": len(inventory),
        "n_regions": len(wide),
        "n_markers": len(markers),
        "n_features": len(wide.columns),
        "spatial_status": "NATIVE_TISSUE_ANATOMY",
        "measurement": "Called ChIP-seq peak summaries",
        "cross_sample_comparability": "pending assay QC",
        "schaefer_projection": False
    }

    (out / "extraction_qc.json").write_text(
        json.dumps(qc, indent=2)
    )

    print(json.dumps(qc, indent=2))


import sys as _roadmap_sys

if __name__ == "__main__" and "--roadmap" in _roadmap_sys.argv:
    extract_roadmap()
    raise SystemExit(0)




# ZHANG_CELLULAR_EXTRACTION
def extract_zhang():
    import argparse
    import json
    import re
    from pathlib import Path
    import numpy as np
    import pandas as pd

    parser = argparse.ArgumentParser()
    parser.add_argument("--zhang", action="store_true")
    parser.add_argument("--root", required=True)
    parser.add_argument("--base", required=True)
    parser.add_argument("--atlas", type=int, choices=[116,416],
                        required=True)
    args = parser.parse_args()

    root = Path(args.root)
    base = Path(args.base)
    n = args.atlas - 16

    source = root / "sources/cellular/zhang2025"
    out = root / f"cellular_molecular/atlas{args.atlas}_zhang"
    out.mkdir(parents=True, exist_ok=True)

    meta = pd.read_csv(
        base / "atlases/custom"
        / f"atlas_schaefer{n}-17N_TianS1-16_merged"
        / "atlas_metadata.csv"
    )

    id_col = next(c for c in
        ["roi","node_index","region_id","id"] if c in meta)

    def norm(x):
        return re.sub(r"[^a-z0-9]","",str(x).lower())

    cortical = meta.loc[meta[id_col].between(1,n)]
    lookup = dict(zip(cortical.label.map(norm), cortical[id_col]))
    assert len(lookup) == n

    ids = pd.Index(range(1,args.atlas+1),name="region_id")

    crosswalk = pd.read_csv(
        root / f"harmonization/atlas{args.atlas}/schaefer_crosswalk.tsv",
        sep="\t"
    )

    assert len(crosswalk) == n
    assert crosswalk.source_7N.is_unique
    assert crosswalk.target_17N.is_unique
    assert crosswalk.source_overlap.min() >= 0.95
    assert crosswalk.target_overlap.min() >= 0.95

    import nibabel as nib

    annot = Path.home() / "nnt-data/atl-schaefer2018/fsaverage5"
    names7 = []

    for hemi in ["L","R"]:
        f = annot / (
            f"atl-Schaefer2018_space-fsaverage5_hemi-{hemi}"
            f"_desc-{n}Parcels7Networks_deterministic.annot"
        )

        _, _, names = nib.freesurfer.read_annot(str(f))

        names7.extend([
            name.decode() for name in names
            if name.decode().startswith("7Networks_")
        ])

    assert len(names7) == n
    assert len(set(names7)) == n

    mapping = dict(zip(
        crosswalk.source_7N,
        crosswalk.target_17N
    ))

    lookup7 = {
        norm(name):mapping[i]
        for i,name in enumerate(names7,1)
    }


    maps = {}
    donor_maps = {}
    qc_maps = {}
    registry = []
    inventory = []

    for f in sorted(source.rglob("*.csv")):
        if not re.search(
            rf"(?<![0-9]){n}_(?:7|17)(?:Net)?", f.name
        ):
            continue

        rel = str(f.relative_to(source))

        try:
            x = pd.read_csv(f)

            # ZHANG_VALIDATED_LOOKUP_SELECTION
            is7 = bool(re.search(rf"{n}_7(?:Net|_)", f.name))

            if "labels" in f.name.lower() or "NaNDropped" in f.name:
                continue

            if "/Lake/" in rel and is7:
                continue

            historical = pd.read_csv(
                root / "sources/schaefer_reference/historical"
                / f"atlas{args.atlas}_historical_lookup.tsv",
                sep="\t"
            )

            historical_lookup = {
                norm(row.historical_label): int(row.target_id)
                for row in historical.itertuples(index=False)
            }

            # Historical 17N naming applies to the 400-parcel
            # Lake representation, not necessarily the 100.
            if is7:
                candidates = [lookup7]

                historical_dir = (
                    root / "sources/schaefer_reference/historical"
                )

                for rev in ["c403458", "d1454a6", "a54c9c4"]:
                    lut = historical_dir / (
                        f"{rev}_Schaefer2018_{n}Parcels_7Networks_order.txt"
                    )

                    if not lut.is_file():
                        continue

                    candidate = {}

                    for line in lut.read_text().splitlines():
                        fields = line.split()

                        if len(fields) < 2:
                            continue

                        if not fields[0].isdigit():
                            continue

                        idx = int(fields[0])

                        if idx not in mapping:
                            continue

                        if not fields[1].startswith("7Networks_"):
                            continue

                        candidate[norm(fields[1])] = mapping[idx]

                    if len(candidate) == n:
                        candidates.append(candidate)

                valid = []

                for candidate in candidates:
                    cols = [
                        c for c in x.columns
                        if norm(c) in candidate
                    ]

                    if len(cols) != n:
                        continue

                    ids_candidate = [
                        candidate[norm(c)] for c in cols
                    ]

                    if len(set(ids_candidate)) == n:
                        valid.append((candidate, ids_candidate))

                if valid:
                    assert all(
                        v[1] == valid[0][1] for v in valid
                    ), "Ambiguous historical parcel mapping"

                    active_lookup = valid[0][0]
                else:
                    active_lookup = lookup7
            elif n == 400:
                active_lookup = historical_lookup
            else:
                active_lookup = lookup

            parcel_cols = [
                c for c in x.columns
                if norm(c) in active_lookup
            ]

            if len(parcel_cols) != n:
                inventory.append({
                    "file":rel,
                    "status":"UNSUPPORTED_SCHEMA",
                    "matched_parcels":len(parcel_cols)
                })
                continue

            parcel_ids = [active_lookup[norm(c)] for c in parcel_cols]
            assert len(set(parcel_ids)) == n

            extra = [c for c in x.columns if c not in parcel_cols]

            is_qc = any(k in f.name.lower() for k in [
                "numdonors","maxdonorpresence"
            ])

            is_donor = "donor_level" in rel.lower()

            if is_qc:
                assert len(x) == 1
                labels = [f.stem]
                destination = qc_maps
                kind = "donor_coverage"

            elif len(extra) == 1:
                assert x[extra[0]].notna().all()
                labels = x[extra[0]].astype(str).tolist()
                destination = donor_maps if is_donor else maps
                kind = (
                    "donor_specific_cellular_expression"
                    if is_donor else
                    "cellular_expression"
                )

            else:
                inventory.append({
                    "file":rel,
                    "status":"LABEL_SCHEMA_REQUIRES_REVIEW",
                    "extra_columns":str(extra)
                })
                continue

            assert len(set(labels)) == len(labels)

            batch = {}
            batch_registry = []

            for i,label in enumerate(labels):
                key = f"{rel}::{label}"

                v = pd.to_numeric(
                    x.loc[i,parcel_cols], errors="raise"
                ).to_numpy(dtype=float)

                assert not np.isinf(v).any()

                series = pd.Series(
                    v,index=parcel_ids
                ).reindex(ids)

                batch[key] = series

                batch_registry.append({
                    "annotation":key,
                    "cell_label":label,
                    "source_file":rel,
                    "measurement":kind,
                    "finite_cortical_regions":int(
                        series.iloc[:n].notna().sum()
                    ),
                    "finite_subcortical_regions":0,
                    "status":"EXTRACTED_QC_PENDING"
                })

            destination.update(batch)
            registry.extend(batch_registry)

            inventory.append({
                "file":rel,
                "status":"EXTRACTED",
                "annotations":len(batch),
                "measurement":kind
            })

        except Exception as e:
            inventory.append({
                "file":rel,
                "status":"FAILED",
                "error":repr(e)
            })

    # Preserve diagnostics even when extraction fails.
    pd.DataFrame(inventory).to_csv(
        out / "source_inventory.tsv",
        sep="\t", index=False
    )

    if not maps:
        print(pd.DataFrame(inventory).to_string(index=False))

    assert maps, "No aggregate cellular maps extracted"

    for name,data in [
        ("cellular_annotations",maps),
        ("donor_specific_annotations",donor_maps),
        ("donor_coverage",qc_maps)
    ]:
        pd.DataFrame(data,index=ids).to_csv(
            out / f"{name}.tsv.gz",
            sep="\t",compression="gzip"
        )

    pd.DataFrame(registry).to_csv(
        out / "annotation_registry.tsv",sep="\t",index=False
    )

    pd.DataFrame(inventory).to_csv(
        out / "source_inventory.tsv",sep="\t",index=False
    )

    report = {
        "status":"ZHANG_EXTRACTION_QC_PENDING",
        "atlas":args.atlas,
        "aggregate_annotations":len(maps),
        "donor_specific_annotations":len(donor_maps),
        "donor_coverage_maps":len(qc_maps),
        "files_extracted":sum(
            r["status"]=="EXTRACTED" for r in inventory
        ),
        "files_requiring_review":sum(
            r["status"]!="EXTRACTED" for r in inventory
        ),
        "parcel_matching":"explicit labels and validated 7N-to-17N crosswalk",
        "subcortical_imputation":False
    }

    (out/"extraction_qc.json").write_text(
        json.dumps(report,indent=2)
    )

    print(json.dumps(report,indent=2))

import sys as _zhang_sys
if __name__ == "__main__" and "--zhang" in _zhang_sys.argv:
    extract_zhang()
    raise SystemExit(0)




# PAK_MITOBRAIN_EXTRACTION
def extract_spatial_biology():
    import argparse
    import json
    from pathlib import Path

    import nibabel as nib
    import numpy as np
    import pandas as pd
    from nilearn.image import resample_to_img

    parser = argparse.ArgumentParser()
    parser.add_argument("--spatial-biology", choices=["pak", "mitobrain"], required=True)
    parser.add_argument("--root", required=True)
    parser.add_argument("--atlas", type=int, choices=[116,416], required=True)
    parser.add_argument("--atlas-image", required=True)
    args = parser.parse_args()

    root = Path(args.root)
    atlas = nib.load(args.atlas_image)
    labels = atlas.get_fdata().astype(int)
    ids = np.arange(1, args.atlas + 1)

    assert np.array_equal(np.unique(labels[labels > 0]), ids)

    if args.spatial_biology == "pak":
        source = root / "sources/cellular/pak2024"
        names = ["ast", "end", "mic", "neu", "oli", "opc"]
    else:
        source = root / "sources/mitobrain"
        names = ["CI", "CII", "CIV", "MitoD", "TRC", "MRC"]

    out = root / "cellular_molecular" / (
        f"atlas{args.atlas}_{args.spatial_biology}"
    )
    out.mkdir(parents=True, exist_ok=True)

    values = pd.DataFrame(index=ids)
    coverage = pd.DataFrame(index=ids)
    registry = []

    for name in names:
        candidates = [
            p for p in source.rglob("*.nii*")
            if p.name in (name + ".nii", name + ".nii.gz")
        ]
        assert len(candidates) == 1, (name, candidates)

        p = candidates[0]
        img = nib.squeeze_image(nib.load(p))
        data = img.get_fdata()
        assert data.ndim == 3

        # Conservative provisional support:
        # exclude zero-valued background.
        valid = np.isfinite(data) & (data != 0)

        numerator = nib.Nifti1Image(
            np.where(valid, data, 0), img.affine
        )
        denominator = nib.Nifti1Image(
            valid.astype(np.float32), img.affine
        )

        def resample(x):
            return resample_to_img(
                x, atlas,
                interpolation="linear",
                force_resample=True,
                copy_header=True,
                fill_value=0
            ).get_fdata()

        num = resample(numerator)
        den = resample(denominator)

        supported = den >= 0.999
        y = np.full(labels.shape, np.nan)
        y[supported] = num[supported] / den[supported]

        means, fractions = [], []

        for i in ids:
            parcel = labels == i
            v = y[parcel]
            finite = np.isfinite(v)
            fraction = float(finite.mean())

            fractions.append(fraction)
            means.append(
                float(v[finite].mean())
                if finite.any() else np.nan
            )

        values[name] = means
        coverage[name] = fractions

        registry.append({
            "annotation": name,
            "source_file": str(p),
            "source_shape": str(img.shape),
            "source_orientation": "".join(nib.aff2axcodes(img.affine)),
            "finite_regions": int(np.isfinite(means).sum()),
            "status": "EXTRACTED_QC_PENDING",
            "support": "finite_nonzero_conservative",
            "hemisphere_mirroring": False
        })

    values.index.name = "region_id"
    coverage.index.name = "region_id"

    values.to_csv(out / "annotations.tsv", sep="\t")
    coverage.to_csv(out / "voxel_coverage.tsv", sep="\t")
    pd.DataFrame(registry).to_csv(
        out / "annotation_registry.tsv", sep="\t", index=False
    )

    qc = {
        "status": "SPATIAL_BIOLOGY_EXTRACTION_QC_PENDING",
        "source": args.spatial_biology,
        "atlas": args.atlas,
        "annotations": len(names),
        "hemisphere_mirroring": False,
        "source_template_validation": "pending",
        "source_mask_validation": "pending"
    }

    (out / "extraction_qc.json").write_text(
        json.dumps(qc, indent=2)
    )
    print(json.dumps(qc, indent=2))


if __name__ == "__main__" and "--spatial-biology" in __import__("sys").argv:
    extract_spatial_biology()
    raise SystemExit(0)




# HPA_QUANTITATIVE_PROTEOMICS
def extract_hpa_mass_spectrometry(root):
    import pandas as pd
    import numpy as np
    import json
    from pathlib import Path

    root = Path(root)
    src = root / "sources/protein"
    out = root / "cellular_molecular/hpa_mass_spectrometry"
    out.mkdir(parents=True, exist_ok=True)

    pattern = (
        r"brain|cortex|cerebr|hippocamp|caudate|"
        r"putamen|thalam|cerebell|amygdal|"
        r"basal ganglia|spinal cord|pons|medulla|"
        r"midbrain|substantia nigra|white matter"
    )

    reports = []

    for filename in (
        "ms_tissue.tsv",
        "ms_tissue_sample_data.tsv"
    ):
        f = src / filename
        assert f.is_file(), f

        x = pd.read_csv(f, sep="\t", low_memory=False)

        required = {"Gene", "Gene name", "Tissue", "Intensity"}
        assert required.issubset(x.columns)

        x = x[
            x["Tissue"].str.contains(
                pattern, case=False, na=False
            )
        ].copy()

        assert len(x) > 0

        x["Intensity"] = pd.to_numeric(
            x["Intensity"], errors="coerce"
        )

        x.loc[
            ~np.isfinite(x["Intensity"]), "Intensity"
        ] = np.nan

        name = f.stem

        x.to_csv(
            out / f"{name}_neural.tsv.gz",
            sep="\t", index=False
        )

        index = ["Tissue"]

        if "sample_name" in x.columns:
            index.append("sample_name")

        if "replicate_nr" in x.columns:
            index.append("replicate_nr")

        matrix = x.pivot_table(
            index=index,
            columns="Gene",
            values="Intensity",
            aggfunc="median"
        )

        matrix.to_csv(
            out / f"{name}_matrix.tsv.gz",
            sep="\t"
        )

        x[["Gene", "Gene name"]].drop_duplicates().to_csv(
            out / f"{name}_gene_dictionary.tsv",
            sep="\t", index=False
        )

        reports.append({
            "source": filename,
            "neural_records": len(x),
            "finite_measurements": int(
                x["Intensity"].notna().sum()
            ),
            "genes_with_measurements": matrix.shape[1],
            "profiles": matrix.shape[0],
            "tissues": sorted(x["Tissue"].unique().tolist())
        })

    report = {
        "status": "PASS_HPA_MASS_SPECTROMETRY",
        "spatial_status": "NATIVE_HPA_ANATOMY",
        "missing_values_preserved": True,
        "intensity_transformation": "none",
        "datasets": reports
    }

    (out / "extraction_qc.json").write_text(
        json.dumps(report, indent=2)
    )

    print(json.dumps(report, indent=2))


if __name__ == "__main__" and "--hpa-ms" in __import__("sys").argv:
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--hpa-ms", action="store_true")
    parser.add_argument("--root", required=True)
    args = parser.parse_args()
    extract_hpa_mass_spectrometry(args.root)
    raise SystemExit(0)




# HPA_NATIVE_PROTEIN_EXTRACTION
def extract_hpa_protein():
    import argparse
    import json
    from pathlib import Path
    import pandas as pd

    parser = argparse.ArgumentParser()
    parser.add_argument("--hpa-protein", action="store_true")
    parser.add_argument("--root", required=True)
    args = parser.parse_args()

    root = Path(args.root)
    source = root / "sources/protein"
    out = root / "cellular_molecular/hpa_native"
    out.mkdir(parents=True, exist_ok=True)

    files = sorted(source.rglob("normal_ihc_data.tsv"))

    if not files:
        files = sorted(source.rglob("normal_ihc_data.tsv.zip"))

    if len(files) != 1:
        raise RuntimeError(
            f"Expected one HPA source, found {files}"
        )

    x = pd.read_csv(
        files[0],
        sep="\t",
        low_memory=False
    )

    required = {
        "Gene", "Gene name", "Tissue",
        "Cell type", "Level", "Reliability"
    }

    if not required.issubset(x.columns):
        raise RuntimeError(
            f"Unexpected HPA schema: {x.columns.tolist()}"
        )

    brain = x.Tissue.astype(str).str.contains(
        r"cortex|cerebellum|hippocamp|"
        r"caudate|putamen|brain|thalam|"
        r"amygdal|spinal cord|hypothalam|"
        r"pons|medulla|midbrain|pallidum",
        case=False,
        regex=True,
        na=False
    )

    x = x.loc[brain].copy()

    if x.empty:
        raise RuntimeError("No nervous-system tissue records")

    x.to_csv(
        out / "all_neural_protein_measurements.tsv.gz",
        sep="\t", index=False
    )

    reliable = x[
        x.Reliability.astype(str).str.lower().isin(
            ["enhanced", "supported"]
        )
    ].copy()

    reliable.to_csv(
        out / "high_confidence_measurements.tsv.gz",
        sep="\t", index=False
    )

    levels = {
        "Not detected": 0,
        "Low": 1,
        "Medium": 2,
        "High": 3
    }

    reliable["ordinal_level"] = reliable.Level.map(levels)

    profiles = reliable.pivot_table(
        index=["Tissue", "Cell type"],
        columns="Gene",
        values="ordinal_level",
        aggfunc="median"
    )

    profiles.to_csv(
        out / "native_protein_profiles.tsv.gz",
        sep="\t"
    )

    report = {
        "status": "PASS_HPA_NATIVE_EXTRACTION",
        "source": str(files[0]),
        "neural_records": len(x),
        "high_confidence_records": len(reliable),
        "genes": int(x.Gene.nunique()),
        "high_confidence_genes": int(
            reliable.Gene.nunique()
        ),
        "tissues": sorted(x.Tissue.unique().tolist()),
        "profile_shape": list(profiles.shape),
        "measurement": "ordinal immunohistochemistry",
        "spatial_status": "NATIVE_ANATOMY",
        "missing_values": "preserved"
    }

    (out / "extraction_qc.json").write_text(
        json.dumps(report, indent=2)
    )

    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    import sys as _hpa_sys
    if "--hpa-protein" in _hpa_sys.argv:
        extract_hpa_protein()
        raise SystemExit(0)




# ALLEN_HIERARCHICAL_PROFILES
def extract_allen_hierarchy():
    import argparse
    import json
    from pathlib import Path
    import pandas as pd
    import numpy as np

    parser = argparse.ArgumentParser()
    parser.add_argument("--allen-hierarchy", action="store_true")
    parser.add_argument("--root", required=True)
    args = parser.parse_args()

    root = Path(args.root)
    native = root / "cellular_molecular" / "allen_native"
    out = root / "cellular_molecular" / "allen_hierarchy"
    out.mkdir(parents=True, exist_ok=True)

    src = root / "sources" / "allen_cells"

    files = list(src.rglob(
        "cluster_to_cluster_annotation_membership.csv"
    ))
    assert len(files) == 1, files

    membership = pd.read_csv(files[0])
    counts = pd.read_csv(
        native / "donor_region_cluster_counts.tsv",
        sep="\t"
    )

    donor_files = list(src.rglob("donor.csv"))
    assert len(donor_files) == 1
    donors = pd.read_csv(donor_files[0])

    assert donors.donor_species.eq("NCBITaxon:9606").all()
    assert set(counts.donor_label.dropna()).issubset(
        set(donors.donor_label)
    )

    level_col = "cluster_annotation_term_set_name"
    id_col = "cluster_annotation_term_label"
    name_col = "cluster_annotation_term_name"

    report = {
        "species": "Homo sapiens",
        "n_donors": int(donors.donor_label.nunique()),
        "levels": {},
        "measurement": "Donor-balanced sampled nucleus fractions"
    }

    for level in ["supercluster", "cluster", "subcluster"]:
        m = membership.loc[
            membership[level_col] == level,
            ["cluster_alias", id_col, name_col]
        ].drop_duplicates()

        assert not m.cluster_alias.duplicated().any()
        assert set(counts.cluster_alias.dropna()).issubset(
            set(m.cluster_alias)
        )

        x = counts.merge(
            m, on="cluster_alias",
            how="left", validate="many_to_one"
        )

        folder = out / level
        folder.mkdir(exist_ok=True)

        m.to_csv(
            folder / "taxonomy_membership.tsv",
            sep="\t", index=False
        )

        for region in [
            "region_of_interest_label",
            "anatomical_division_label"
        ]:
            valid = x.dropna(
                subset=[region, "donor_label", id_col]
            )

            wide = valid.groupby([
                "donor_label", region, id_col
            ])["n_nuclei"].sum().unstack(
                fill_value=0
            )

            fractions = wide.div(wide.sum(axis=1), axis=0)

            assert np.allclose(fractions.sum(axis=1), 1)

            pooled = fractions.groupby(level=region).mean()
            coverage = fractions.groupby(level=region).size()

            wide.to_csv(
                folder / f"{region}_counts.tsv", sep="\t"
            )
            fractions.to_csv(
                folder / f"{region}_donor_fractions.tsv", sep="\t"
            )
            pooled.to_csv(
                folder / f"{region}_mean_fractions.tsv", sep="\t"
            )
            coverage.to_csv(
                folder / f"{region}_donor_coverage.tsv",
                sep="\t", header=["n_donors"]
            )

        report["levels"][level] = {
            "n_cell_types": int(m[id_col].nunique()),
            "n_mapped_aliases": int(m.cluster_alias.nunique())
        }

    report["status"] = "PASS_ALLEN_HIERARCHICAL_EXTRACTION"
    report["spatial_status"] = "NATIVE_ANATOMY"

    (out / "extraction_qc.json").write_text(
        json.dumps(report, indent=2)
    )

    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    import sys as _hierarchy_sys
    if "--allen-hierarchy" in _hierarchy_sys.argv:
        extract_allen_hierarchy()
        raise SystemExit(0)


#!/usr/bin/env python3


def extract_allen_populations(root):
    from pathlib import Path
    import pandas as pd
    import json

    root = Path(root)
    src = root / "sources/allen_cells"
    out = root / "cellular_molecular/allen_native"
    out.mkdir(parents=True, exist_ok=True)

    files = list(src.rglob("cell_metadata.csv"))
    assert len(files) == 1, files

    cols = [
        "donor_label",
        "region_of_interest_label",
        "anatomical_division_label",
        "cluster_alias"
    ]

    parts = []
    total = 0

    for chunk in pd.read_csv(
        files[0], usecols=cols, chunksize=250000
    ):
        total += len(chunk)

        counts = (
            chunk.groupby(cols, dropna=False)
            .size()
            .rename("n_nuclei")
            .reset_index()
        )
        parts.append(counts)
        print("Processed nuclei:", total, flush=True)

    counts = (
        pd.concat(parts, ignore_index=True)
        .groupby(cols, dropna=False)["n_nuclei"]
        .sum()
        .reset_index()
    )

    assert counts.n_nuclei.sum() == total

    counts.to_csv(
        out / "donor_region_cluster_counts.tsv",
        sep="\t", index=False
    )

    for region in [
        "region_of_interest_label",
        "anatomical_division_label"
    ]:
        valid = counts.dropna(
            subset=[region, "donor_label", "cluster_alias"]
        )

        grouped = (
            valid.groupby([
                "donor_label", region, "cluster_alias"
            ])["n_nuclei"].sum()
        )

        wide = grouped.unstack(
            "cluster_alias", fill_value=0
        )

        fractions = wide.div(
            wide.sum(axis=1), axis=0
        )

        fractions.to_csv(
            out / f"{region}_donor_fractions.tsv",
            sep="\t"
        )

        pooled = fractions.groupby(level=region).mean()
        pooled.to_csv(
            out / f"{region}_mean_fractions.tsv",
            sep="\t"
        )

        fractions.groupby(level=region).size().to_csv(
            out / f"{region}_donor_coverage.tsv",
            sep="\t", header=["n_donors"]
        )

    qc = {
        "status": "PASS_ALLEN_NATIVE_CLUSTER_EXTRACTION",
        "n_nuclei": int(total),
        "n_donors": int(counts.donor_label.nunique()),
        "n_clusters": int(counts.cluster_alias.nunique()),
        "n_regions": int(
            counts.region_of_interest_label.nunique()
        ),
        "n_divisions": int(
            counts.anatomical_division_label.nunique()
        ),
        "measurement": "sampled nucleus fractions",
        "aggregation": "equal donor weighting",
        "taxonomy_mapping": "pending validated taxonomy join",
        "spatial_harmonization": "pending"
    }

    (out / "extraction_qc.json").write_text(
        json.dumps(qc, indent=2)
    )
    print(json.dumps(qc, indent=2))


if __name__ == "__main__":
    import sys

    if "--allen-extract" in sys.argv:
        import argparse

        ap = argparse.ArgumentParser()
        ap.add_argument("--allen-extract", action="store_true")
        ap.add_argument("--root", required=True)
        args = ap.parse_args()

        extract_allen_populations(args.root)
        sys.exit(0)



def extract_neuromaps_inventory(root):
    import json
    from pathlib import Path
    import pandas as pd
    import neuromaps
    from neuromaps import datasets

    out = Path(root) / "cellular_molecular/neuromaps"
    out.mkdir(parents=True, exist_ok=True)

    annotations = datasets.available_annotations(
        return_restricted=False
    )

    df = pd.DataFrame(
        annotations,
        columns=["source", "descriptor", "space", "density"]
    )

    df["annotation_id"] = (
        df.source + "_" + df.descriptor
    )

    df["status"] = "available_public"

    df.to_csv(
        out / "complete_inventory.tsv",
        sep="\t", index=False
    )

    unique = df.groupby(
        ["source", "descriptor"]
    ).agg(
        n_representations=("space", "size"),
        spaces=("space", lambda x: ";".join(sorted(set(x))))
    ).reset_index()

    unique.to_csv(
        out / "unique_annotations.tsv",
        sep="\t", index=False
    )

    qc = {
        "neuromaps_version": neuromaps.__version__,
        "n_spatial_representations": len(df),
        "n_unique_annotations": len(unique),
        "status": "PASS_NEUROMAPS_INVENTORY"
    }

    (out / "inventory_qc.json").write_text(
        json.dumps(qc, indent=2)
    )

    print(json.dumps(qc, indent=2))


if __name__ == "__main__":
    import sys

    if "--neuromaps-inventory" in sys.argv:
        import argparse

        ap = argparse.ArgumentParser()
        ap.add_argument(
            "--neuromaps-inventory", action="store_true"
        )
        ap.add_argument("--root", required=True)

        args = ap.parse_args()

        extract_neuromaps_inventory(args.root)
        sys.exit(0)




# ============================================================
# Allen Brain Cell Atlas: public metadata acquisition
# ============================================================

def acquire_allen_metadata(destination):
    import json
    import urllib.request
    import urllib.parse
    import xml.etree.ElementTree as ET
    from pathlib import Path

    root = Path(destination)
    root.mkdir(parents=True, exist_ok=True)

    base = "https://allen-brain-cell-atlas.s3.amazonaws.com"

    prefixes = [
        "metadata/WHB-10Xv3/20241115/",
        "metadata/WHB-taxonomy/20240330/"
    ]

    ns = {
        "s": "http://s3.amazonaws.com/doc/2006-03-01/"
    }

    registry = []

    for prefix in prefixes:

        token = None
        found = 0

        while True:

            params = {
                "list-type": "2",
                "prefix": prefix
            }

            if token:
                params["continuation-token"] = token

            url = base + "/?" + urllib.parse.urlencode(params)

            with urllib.request.urlopen(url, timeout=120) as r:
                tree = ET.fromstring(r.read())

            for obj in tree.findall("s:Contents", ns):

                key = obj.findtext("s:Key", namespaces=ns)
                size = int(obj.findtext("s:Size", namespaces=ns))

                if key.endswith("/") or size == 0:
                    continue

                found += 1

                target = root / key
                target.parent.mkdir(parents=True, exist_ok=True)

                source_url = (
                    base + "/" + urllib.parse.quote(key)
                )

                if target.exists() and target.stat().st_size == size:

                    print("CACHED:", key, flush=True)

                else:

                    print("DOWNLOADING:", key, size, flush=True)

                    tmp = target.with_suffix(
                        target.suffix + ".part"
                    )

                    urllib.request.urlretrieve(source_url, tmp)

                    assert tmp.stat().st_size == size

                    tmp.replace(target)

                registry.append({
                    "source": "Allen Brain Cell Atlas",
                    "release_prefix": prefix,
                    "source_url": source_url,
                    "relative_path": key,
                    "size_bytes": size,
                    "status": "downloaded"
                })

                (root / "acquisition_registry.json").write_text(
                    json.dumps(registry, indent=2)
                )

            token = tree.findtext(
                "s:NextContinuationToken",
                namespaces=ns
            )

            if not token:
                break

        if found == 0:
            raise RuntimeError(
                f"No metadata found for {prefix}"
            )

    print("FILES:", len(registry))
    print("BYTES:", sum(r["size_bytes"] for r in registry))
    print("PASS_ALLEN_METADATA_ACQUISITION")


if __name__ == "__main__":
    import sys

    if "--acquire-allen" in sys.argv:

        import argparse

        ap = argparse.ArgumentParser()

        ap.add_argument(
            "--acquire-allen", action="store_true"
        )

        ap.add_argument(
            "--destination", required=True
        )

        args = ap.parse_args()

        acquire_allen_metadata(args.destination)

        sys.exit(0)



import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

parser = argparse.ArgumentParser()
parser.add_argument("--root", required=True)
args = parser.parse_args()

root = Path(args.root)
source = root / "sources/hansen_receptors"
out = root / "cellular_molecular"
out.mkdir(parents=True, exist_ok=True)

commit = subprocess.check_output(
    ["git", "-C", str(source), "rev-parse", "HEAD"],
    text=True
).strip()

receptors = np.load(
    source / "data/receptor_names_pet.npy",
    allow_pickle=False
).astype(str)

assert len(receptors) == 19
assert len(set(receptors)) == 19

registry = []

for scale in (100, 400):

    folder = out / f"schaefer{scale}_native"
    folder.mkdir(exist_ok=True)

    coords = pd.read_csv(
        source / "data/schaefer/coordinates"
        / f"Schaefer_{scale}_centres.txt",
        sep=r"\s+",
        header=None,
        names=["parcel", "x", "y", "z"]
    )

    assert len(coords) == scale
    assert coords["parcel"].is_unique

    coords.to_csv(
        folder / "source_coordinates.tsv",
        sep="\t", index=False
    )

    p = source / "results" / (
        f"receptor_data_scale{scale:03d}.csv"
    )

    aggregated = pd.read_csv(p, header=None)
    assert aggregated.shape == (scale, 19)

    aggregated.columns = [
        f"hansen_aggregate_{r}" for r in receptors
    ]

    aggregated.index = coords["parcel"]
    aggregated.index.name = "source_parcel"

    individual = {}

    files = sorted(
        (source / "data/PET_parcellated"
         / f"scale{scale}").glob("*.csv")
    )

    assert len(files) == 38

    for f in files:

        values = pd.read_csv(
            f, header=None
        ).to_numpy(dtype=float).ravel()

        assert len(values) == scale

        label = f"hansen_pet_{f.stem}"
        individual[label] = values

        registry.append({
            "annotation": label,
            "category": "individual_PET_tracer",
            "resolution": scale,
            "source_file": str(f.relative_to(source)),
            "source_commit": commit,
            "finite_regions": int(np.isfinite(values).sum()),
            "status": "native_extracted"
        })

    tracers = pd.DataFrame(
        individual,
        index=aggregated.index
    )

    for label in aggregated.columns:

        registry.append({
            "annotation": label,
            "category": "aggregated_receptor",
            "resolution": scale,
            "source_file": str(p.relative_to(source)),
            "source_commit": commit,
            "finite_regions": int(
                np.isfinite(aggregated[label]).sum()
            ),
            "status": "native_extracted"
        })

    combined = pd.concat(
        [aggregated, tracers], axis=1
    )

    assert combined.shape == (scale, 57)

    aggregated.to_csv(
        folder / "aggregated_receptors.tsv",
        sep="\t"
    )

    tracers.to_csv(
        folder / "individual_tracers.tsv",
        sep="\t"
    )

    combined.to_csv(
        folder / "all_hansen_annotations.tsv",
        sep="\t"
    )

    print(
        f"Schaefer{scale}: "
        f"{combined.shape[0]} parcels, "
        f"{combined.shape[1]} annotations"
    )

pd.DataFrame(registry).to_csv(
    out / "hansen_annotation_registry.tsv",
    sep="\t", index=False
)

qc = {
    "source": "Hansen receptor atlas",
    "source_commit": commit,
    "resolutions": [100, 400],
    "aggregated_receptors": 19,
    "individual_tracers": 38,
    "unique_annotation_labels": 57,
    "harmonization_status": "pending",
    "cell_type_extraction_status": "pending"
}

(out / "hansen_extraction_qc.json").write_text(
    json.dumps(qc, indent=2)
)

print(json.dumps(qc, indent=2))
print("PASS_HANSEN_NATIVE_EXTRACTION")


# Autoradiography: preserve native anatomical regions.

auto = source / "data/autoradiography"
auto_out = out / "autoradiography_native"
auto_out.mkdir(exist_ok=True)

region_names = np.load(
    auto / "RegionNames.npy", allow_pickle=True
).astype(str).ravel()

receptor_names = np.load(
    auto / "ReceptorNames.npy", allow_pickle=True
).astype(str).ravel()

for p in sorted(auto.glob("ReceptData*.npy")):
    values = np.load(p, allow_pickle=False)

    print(p.name, values.shape)

    expected = (len(region_names), len(receptor_names))

    if values.shape != expected:
        print("QC_PENDING: incompatible dimensions", p.name)
        continue

    df = pd.DataFrame(
        values,
        index=region_names,
        columns=receptor_names
    )

    df.index.name = "source_region"

    df.to_csv(
        auto_out / f"{p.stem}.tsv",
        sep="\t"
    )

    print("EXTRACTED:", p.stem, df.shape)

print("PASS_AUTORADIOGRAPHY_EXPORT")


#!/bin/bash
#SBATCH --job-name=BM_FINAL
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=06:00:00

set -eo pipefail

source ~/brainmaps_env.sh
cd "$REPO"

STAGE="$1"

case "$STAGE" in

surfacearea)
    "$PY" -u reproducibility/harmonize_surfacearea.py
    ;;

epigenomics)
    "$PY" -u reproducibility/qc_epigenomics.py
    ;;

myelin)
    "$PY" -u reproducibility/extract_lifespan_myelin.py
    ;;

clock)
    "$PY" -u reproducibility/predict_cortical_methylation_age.py
    "$PY" -u reproducibility/aggregate_cortical_methylation_age.py
    "$PY" -u reproducibility/calibrate_cortical_methylation_age.py
    ;;

catalogue)
    "$PY" -u reproducibility/build_annotation_audit.py
    "$PY" -u reproducibility/audit_adult_gene_coverage.py
    ;;

consolidate)
    "$PY" -u reproducibility/inventory_annotation_spaces.py
    "$PY" -u reproducibility/consolidate_qc.py
    "$PY" -u reproducibility/finalization_report.py
    ;;

*)
    echo "Unknown stage: $STAGE"
    exit 1
    ;;

esac

echo "PASS_EXECUTION_$STAGE"

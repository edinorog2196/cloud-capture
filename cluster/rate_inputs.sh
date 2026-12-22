#!/bin/bash
# Shared by the rate submitter, Slurm workers and summary packer.
select_rate_inputs() {
    local version stem
    QC_REBUILD_MODEL="${QC_REBUILD_MODEL:-}"
    if [[ ${CLOUD_CAPTURE_HISTORICAL:-} != 1 || -n "$QC_REBUILD_MODEL" ]]; then
        QC_REBUILD_MODEL=${QC_REBUILD_MODEL:-legacy}
        case "$QC_REBUILD_MODEL" in
            legacy) QC_TABLE_VARIANT=original; QC_TAG=qcl2cv2; version=2 ;;
            corrected) QC_TABLE_VARIANT=corrected; QC_TAG=qca5cv2; version=5 ;;
            *) echo "ERROR: QC_REBUILD_MODEL must be legacy or corrected." >&2; return 2 ;;
        esac
        GRID_ROOT="${GRID_ROOT:-$PROJECT/data/output/qc_rebuild_v5_15gyr}"
        if [[ "$GRID_ROOT" != /* ]]; then GRID_ROOT="$PROJECT/$GRID_ROOT"; fi
        QC_TABLE="$GRID_ROOT/download/qc_table_alpha_f_chi_${QC_REBUILD_MODEL}_v${version}.npz"
        RESULTS_DIR="$PROJECT/data/output/responses_coulomb_v2"
        export QC_REBUILD_MODEL GRID_ROOT
        return 0
    fi
    RESULTS_DIR="${RESULTS_DIR:-$PROJECT/data/input/responses}"
    QC_TABLE_VARIANT="${QC_TABLE_VARIANT:-original}"
    case "$QC_TABLE_VARIANT" in
        original) QC_TABLE="${QC_TABLE:-$PROJECT/data/input/cloud/qc_table_alpha_f_chi.npz}" ;;
        *) echo "ERROR: QC_TABLE_VARIANT must be original." >&2; return 2 ;;
    esac
    case "${QC_TABLE##*/}" in
        qc_table_alpha_f_chi.npz) QC_TAG=qclegacy ;;
        qc_table_alpha_f_chi_*_v*.npz)
            echo "Select QC_REBUILD_MODEL for a rebuilt table." >&2
            return 2 ;;
        *)
            stem="${QC_TABLE##*/}"
            stem="${stem%.npz}"
            stem="${stem//_/}"
            stem="${stem//-/}"
            QC_TAG="qc${stem//./p}" ;;
    esac
}

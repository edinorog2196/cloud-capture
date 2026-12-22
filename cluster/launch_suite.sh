#!/bin/bash
# Slurm submits each subsequent case only after the previous summary is packed.
# Source cluster/local.env and choose QC_REBUILD_MODEL=legacy or corrected.
# SUBMIT_DRY_RUN=1 previews without submitting.
# Optional positional case names select/restart a subset, in the given order.
set -euo pipefail
PROJECT="${PROJECT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
export PROJECT
export N_SAMPLES="${N_SAMPLES:-1000000}"
export N_BATCHES="${N_BATCHES:-20}"

cases=(legacy_p01 spin_gwtc5 spin_gaussian age_1e6_1e10 legacy_all probability_005
       probability_02 radius_msigma radius_alternative radius_thomas mmax80 mmax50 p0_03 p0_07)
if (( $# )); then cases=("$@"); fi

# In paired runs the remaining arguments carry each model across Slurm jobs.
# The single-scan submitter and its continuation inherit only the current model.
if [[ "${QC_REBUILD_MODEL:-}" == both ]]; then
    cases=("${cases[@]/#/legacy:}" "${cases[@]/#/corrected:}")
fi
# Validate all requested cases before submitting anything.
for target in "${cases[@]}"; do
    case "$target" in
        legacy:*|corrected:*) name="${target#*:}" ;;
        *) name="$target" ;;
    esac
    case "$name" in
        legacy_p01|spin_gwtc5|spin_gaussian|age_1e6_1e10|legacy_all|probability_005|probability_02|radius_msigma|radius_alternative|radius_thomas|mmax80|mmax50|p0_03|p0_07) ;;
        *) echo "Unknown suite case: $name" >&2; exit 2 ;;
    esac
done

for ((case_index=0; case_index<${#cases[@]}; case_index++)); do
    (
        name="${cases[case_index]}"
        if [[ "$name" == *:* ]]; then
            export QC_REBUILD_MODEL="${name%%:*}"
            name="${name#*:}"
        fi
        # Isolate each case from the previous case and stale single-run overrides.
        unset OUTPUT_DIR SUMMARY_FILE EXPECTED_COUNT TASK_STRIDE
        if [[ ${CLOUD_CAPTURE_HISTORICAL:-} == 1 && -z "${QC_REBUILD_MODEL:-}" ]]; then
            export QC_TABLE_VARIANT=original
            export QC_TABLE="$PROJECT/data/input/cloud/qc_table_alpha_f_chi.npz"
        fi
        export REQUIRE_P_LOW=1 PROBABILITY_THRESHOLD=0.1 REQUIRE_JOINT_FIELDS=1
        export SPIN_DISTRIBUTION=uniform GAUSSIAN_SPIN_MEAN=0.7 GAUSSIAN_SPIN_SIGMA=0.15
        export BH_AGE_MIN_YR=1e8 BH_AGE_MAX_YR=1e10
        export R_MAX_MODEL=power_law R_INFL_A=0.75 R_INFL_B=1.601
        export BH_DISTS='5:100:0.5;5:100:1;5:100:1.5'
        export P0=0.5 XI=3 DETECTOR=aLIGO_O4 ET_DETECTOR=none
        export POPULATION_MODEL=rasskazov POPULATION_AGE_GYR=12 POPULATION_K=0.00286
        export INVALID_CLOUD_STATE_POLICY=gw_only CLOUD_RESPONSE_Q_POLICY=nearest
        export SUBMIT_PREPARE_JOB=1
        # Slice the nonempty list directly. An empty array fails under set -u on Bash 3.
        export SUITE_NEXT_CASES="${cases[*]:case_index+1}"
        case "$name" in
            legacy_p01) ;;  # Fiducial uniform spin and Ptot<=0.1 for the selected model.
            spin_gwtc5) export SPIN_DISTRIBUTION=GWTC-5 ;;
            spin_gaussian) export SPIN_DISTRIBUTION=gaussian ;;
            age_1e6_1e10) export BH_AGE_MIN_YR=1e6 ;;
            legacy_all) export REQUIRE_P_LOW=0 ;;
            probability_005) export PROBABILITY_THRESHOLD=0.05 ;;
            probability_02) export PROBABILITY_THRESHOLD=0.2 ;;
            radius_msigma) export R_MAX_MODEL=m_sigma ;;
            # Hannah full sample, 2*M_SMBH convention with gamma_star=3/2.
            radius_alternative) export R_INFL_A=0.62 R_INFL_B=1.711 ;;
            # Thomas radius in the same 2*M_SMBH convention.
            radius_thomas) export R_INFL_A=0.811965811965812 R_INFL_B=1.3475242706135948 ;;
            mmax80) export BH_DISTS='5:80:0.5;5:80:1;5:80:1.5' ;;
            mmax50) export BH_DISTS='5:50:0.5;5:50:1;5:50:1.5' ;;
            p0_03) export P0=0.3 ;;
            p0_07) export P0=0.7 ;;
        esac
        echo "Suite case: $name"
        bash "$PROJECT/cluster/submit_detection_rate_scan.sh"
    )
    # Dry runs preview every case; real runs submit just the first case.
    # The dependent Slurm continuation takes responsibility for the remainder.
    if [[ "${SUBMIT_DRY_RUN:-0}" != "1" ]]; then break; fi
done

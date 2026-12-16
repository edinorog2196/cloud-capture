#!/bin/bash

# Final aggregation job for launch_detection_rates.slurm array chunks.
# It runs after all detection-rate array jobs complete successfully and packs
# the lightweight metadata.json + rates.npz files into one portable archive.

#SBATCH --job-name=cloud_rates_cosmo_pack
#SBATCH --time=02:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --output=logs/%x_%j.log

set -euo pipefail
umask 027

PROJECT="${PROJECT:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}}"
VENV="${VENV:-$PROJECT/.venv}"
PYTHON="${PYTHON:-$VENV/bin/python}"
# Slurm copies this script to its spool, so use the project's helper there.
inputs_script="$PROJECT/cluster/rate_inputs.sh"
if [[ ! -f "$inputs_script" ]]; then inputs_script="$(dirname "${BASH_SOURCE[0]}")/rate_inputs.sh"; fi
source "$inputs_script"
select_rate_inputs
XI="${XI:-3}"
# Audited population and detector model; separate output namespace from old runs.
POPULATION_MODEL="${POPULATION_MODEL:-rasskazov}"
POPULATION_AGE_GYR="${POPULATION_AGE_GYR:-12}"
POPULATION_K="${POPULATION_K:-0.00286}"
INVALID_CLOUD_STATE_POLICY="${INVALID_CLOUD_STATE_POLICY:-gw_only}"
CLOUD_RESPONSE_Q_POLICY="${CLOUD_RESPONSE_Q_POLICY:-nearest}"
export POPULATION_MODEL POPULATION_AGE_GYR POPULATION_K INVALID_CLOUD_STATE_POLICY CLOUD_RESPONSE_Q_POLICY
case "$POPULATION_MODEL" in fixed|rasskazov) ;; *) echo "Invalid POPULATION_MODEL" >&2; exit 2 ;; esac
case "$INVALID_CLOUD_STATE_POLICY" in error|gw_only) ;; *) echo "Invalid cloud-state policy" >&2; exit 2 ;; esac
case "$CLOUD_RESPONSE_Q_POLICY" in error|nearest) ;; *) echo "Invalid response-q policy" >&2; exit 2 ;; esac
MODEL_TAG="normv2_snr4_pop${POPULATION_MODEL}_T${POPULATION_AGE_GYR}_k${POPULATION_K}_state${INVALID_CLOUD_STATE_POLICY}_q${CLOUD_RESPONSE_Q_POLICY}"
MODEL_TAG="${MODEL_TAG//./p}"

XI_TAG="${XI//-/m}"
XI_TAG="${XI_TAG//./p}"
N_SAMPLES="${N_SAMPLES:-1000000}"
if (( N_SAMPLES % 1000000 == 0 )); then
    SAMPLE_TAG="$((N_SAMPLES / 1000000))M"
else
    SAMPLE_TAG="$N_SAMPLES"
fi
OUTPUT_DIR="${OUTPUT_DIR:-$PROJECT/data/output/rates/det_run_${MODEL_TAG}_${SAMPLE_TAG}_O4_Mmax100_beta0p5-1-1p5_p00p5_xi${XI_TAG}_rinfA0p75B1p601_${QC_TAG}_spinuniform_plow0p1}"
SUMMARY_FILE="${SUMMARY_FILE:-$PROJECT/data/output/rates_summaries/det_run_summary_${MODEL_TAG}_${SAMPLE_TAG}_O4_Mmax100_beta0p5-1-1p5_p00p5_xi${XI_TAG}_rinfA0p75B1p601_${QC_TAG}_spinuniform_plow0p1.npz}"
REQUIRE_JOINT_FIELDS="${REQUIRE_JOINT_FIELDS:-0}"
PACK_OPTIONS=()
if [[ -z "${SCAN_PLAN:-}" && -f "$OUTPUT_DIR/scan_plan.json" ]]; then
    SCAN_PLAN="$OUTPUT_DIR/scan_plan.json"
fi
if [[ -n "${SCAN_PLAN:-}" ]]; then
    PACK_OPTIONS+=(--expected-grid-file "$SCAN_PLAN")
else
    EXPECTED_COUNT="${EXPECTED_COUNT:-12288}"
fi
if [[ -n "${EXPECTED_COUNT:-}" ]]; then
    PACK_OPTIONS+=(--expected-count "$EXPECTED_COUNT")
fi
case "$REQUIRE_JOINT_FIELDS" in
    1) PACK_OPTIONS+=(--require-joint-fields) ;;
    0) ;;
    *) echo "ERROR: REQUIRE_JOINT_FIELDS must be 0 or 1." >&2; exit 2 ;;
esac

if [[ "${DRY_RUN:-0}" == "1" ]]; then
    printf 'command='
    printf ' %q' "$PYTHON" -u "$PROJECT/scripts/detection_scan_summary.py" pack \
        "$OUTPUT_DIR" "$SUMMARY_FILE" "${PACK_OPTIONS[@]}"
    printf '\n'
    exit 0
fi

echo "started_at=$(date -Is)"
echo "batch_node=$(hostname -f)"
echo "project=$PROJECT"
echo "output_dir=$OUTPUT_DIR"
echo "summary_file=$SUMMARY_FILE"
echo "expected_count=${EXPECTED_COUNT:-from scan plan}"
echo "require_joint_fields=$REQUIRE_JOINT_FIELDS"

"$PYTHON" -u "$PROJECT/scripts/detection_scan_summary.py" pack \
    "$OUTPUT_DIR" "$SUMMARY_FILE" "${PACK_OPTIONS[@]}"

echo "finished_at=$(date -Is)"

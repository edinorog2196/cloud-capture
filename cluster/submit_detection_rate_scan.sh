#!/bin/bash

# Submit the 1M-sample O4 (optional ET) Vdet_cosmo scan as Slurm array chunks,
# automatically counting the selected BH_DISTS cases (12288 points by default),
# then submit one dependent packing job with a self-describing filename such
# as det_run_summary_1M_O4_Mmax100_beta0p5-..._p00p5_rinfA0p75B1p601_qcl2cv2_spinuniform_plow0p1.npz.
#
# Default grid:
#   M_BH,max = 100 Msun
#   beta     = 0.5, 1.0, 1.5
#   f, mu    = the same 64 x 64 grids used before
#
# Usage on the cluster:
#   export QC_REBUILD_MODEL=legacy  # or corrected
#   ./submit_detection_rate_scan.sh
#
# Useful overrides:
#   ARRAY_CONCURRENCY=16 ./submit_detection_rate_scan.sh  # per array
#   N_SAMPLES=100000 ./submit_detection_rate_scan.sh
#   BH_DISTS="5:100:0.5;5:100:1;5:100:1.5" ./submit_detection_rate_scan.sh
#   P0=0.3 ./submit_detection_rate_scan.sh  # mass-segregation strength
#   XI=3 ./submit_detection_rate_scan.sh  # multiplicative variance correction
#   BH_AGE_MIN_YR=1e7 ./submit_detection_rate_scan.sh  # log-uniform age lower bound
#   REQUIRE_P_LOW=1 ./submit_detection_rate_scan.sh  # P_total <= 0.1
#   REQUIRE_P_LOW=0 ./submit_detection_rate_scan.sh  # use all energy-kernel points
#   RUN_SUFFIX=joint REQUIRE_JOINT_FIELDS=1 ./submit_detection_rate_scan.sh

set -euo pipefail

PROJECT="${PROJECT:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}}"
launcher_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "$launcher_dir/slurm_mail.sh"
configure_slurm_mail "$PROJECT/cluster/mail.conf"
PYTHON="${PYTHON:-$PROJECT/.venv/bin/python}"
source "$launcher_dir/rate_inputs.sh"
select_rate_inputs
# Four arrays with 16 simultaneous four-CPU workers each allow 256 CPUs.
# Keep the smaller throttle for corrected grids. Preparation on either
# rebuilt grid keeps its original reservation.
cpus_per_worker="${SBATCH_CPUS_PER_TASK:-4}"
prepare_mem="${RATE_WORKER_MEM:-32G}"
worker_mem="$prepare_mem"
if [[ "$QC_REBUILD_MODEL" == corrected ]]; then
    ARRAY_CONCURRENCY="${ARRAY_CONCURRENCY:-8}"
else
    ARRAY_CONCURRENCY="${ARRAY_CONCURRENCY:-16}"
    if [[ "$QC_REBUILD_MODEL" == legacy ]]; then
        worker_mem="${RATE_WORKER_MEM:-30G}"
        # A queued continuation inherits the original environment. Read this
        # optional per-grid value at submission time, without sourcing code.
        mem_file="$GRID_ROOT/legacy_rate_worker_mem"
        if [[ -e "$mem_file" ]]; then
            [[ -f "$mem_file" && -r "$mem_file" ]] || { echo "Cannot read $mem_file" >&2; exit 2; }
            worker_mem=$(<"$mem_file")
            if [[ ! "$worker_mem" =~ ^[1-9][0-9]*G$ ]]; then
                echo "Expected one memory request such as 30G in $mem_file" >&2
                exit 2
            fi
            echo "Using legacy worker memory from $mem_file"
        fi
    else
        prepare_mem="${RATE_WORKER_MEM:-8G}"
        worker_mem="$prepare_mem"
    fi
fi
N_SAMPLES="${N_SAMPLES:-1000000}"
N_BATCHES="${N_BATCHES:-20}"
# Mass-segregation strength in p_i = p0 * M_i / M_BH,max.  This is unrelated
# to PROBABILITY_THRESHOLD, which controls the transition-probability mask.
P0="${P0:-0.5}"
# Not the BH spin Xi or the capture-response coordinate xi.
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

# Export defaults as well as overrides to preparation, worker, and packing jobs.
REQUIRE_JOINT_FIELDS="${REQUIRE_JOINT_FIELDS:-0}"
export PROJECT PYTHON QC_TABLE_VARIANT QC_TABLE XI REQUIRE_JOINT_FIELDS
if [[ "$REQUIRE_JOINT_FIELDS" != "0" && "$REQUIRE_JOINT_FIELDS" != "1" ]]; then
    echo "ERROR: REQUIRE_JOINT_FIELDS must be 0 or 1." >&2
    exit 2
fi
REQUIRE_P_LOW="${REQUIRE_P_LOW:-1}"
PROBABILITY_THRESHOLD="${PROBABILITY_THRESHOLD:-0.1}"
DETECTOR="${DETECTOR:-aLIGO_O4}"
ET_DETECTOR="${ET_DETECTOR:-none}"
SPIN_DISTRIBUTION="${SPIN_DISTRIBUTION:-uniform}"
GAUSSIAN_SPIN_MEAN="${GAUSSIAN_SPIN_MEAN:-0.7}"
GAUSSIAN_SPIN_SIGMA="${GAUSSIAN_SPIN_SIGMA:-0.15}"
# Primary-BH ages are sampled log-uniformly over this interval (years).
BH_AGE_MIN_YR="${BH_AGE_MIN_YR:-1e8}"
BH_AGE_MAX_YR="${BH_AGE_MAX_YR:-1e10}"
R_MAX_MODEL="${R_MAX_MODEL:-power_law}"
# Keep these fallbacks aligned with R_INFL_A_DEFAULT/R_INFL_B_DEFAULT in fast_rates.py.
R_INFL_A="${R_INFL_A:-0.75}"
R_INFL_B="${R_INFL_B:-1.601}"
# Slurm --export uses commas to separate variables.
BH_DISTS="${BH_DISTS:-5:100:0.5;5:100:1;5:100:1.5}"
BH_DISTS="${BH_DISTS//,/;}"
BH_DISTS="${BH_DISTS//\//:}"
MTOT_SOURCE_MIN="${MTOT_SOURCE_MIN:-8}"
MTOT_SOURCE_MAX="${MTOT_SOURCE_MAX:-250}"
DL2_MTOT_Z_MAX="${DL2_MTOT_Z_MAX:-400}"
ET_DL2_MTOT_Z_MAX="${ET_DL2_MTOT_Z_MAX:-5250}"
SUBMIT_PREPARE_JOB="${SUBMIT_PREPARE_JOB:-1}"
# Four 249-element arrays plus the prepare and pack jobs total 998 submitted
# jobs, staying below the cluster's 1000-job/user limit.
WORKERS_PER_ARRAY="${WORKERS_PER_ARRAY:-249}"
ARRAY_COUNT="${ARRAY_COUNT:-4}"
if ! [[ "$WORKERS_PER_ARRAY" =~ ^[1-9][0-9]*$ && "$ARRAY_COUNT" =~ ^[1-9][0-9]*$ &&
        "$cpus_per_worker" =~ ^[1-9][0-9]*$ &&
        "$ARRAY_CONCURRENCY" =~ ^[1-9][0-9]*$ && "$SUBMIT_PREPARE_JOB" =~ ^[01]$ ]]; then
    echo "ERROR: array size, count, concurrency and CPUs per task must be positive integers, and SUBMIT_PREPARE_JOB must be 0 or 1." >&2
    exit 2
fi
TASK_STRIDE="${TASK_STRIDE:-$((WORKERS_PER_ARRAY * ARRAY_COUNT))}"

tag_value() {
    local value="$1"
    value="${value//-/m}"
    value="${value//./p}"
    printf '%s' "$value"
}

if [[ "$REQUIRE_P_LOW" == "1" ]]; then
    P_MODE_TAG="plow$(tag_value "$PROBABILITY_THRESHOLD")"
elif [[ "$REQUIRE_P_LOW" == "0" ]]; then
    P_MODE_TAG="plownone"
else
    echo "ERROR: REQUIRE_P_LOW must be 0 or 1." >&2
    exit 2
fi
case "$SPIN_DISTRIBUTION" in
    uniform|GWTC-5|gaussian) ;;
    *)
        echo "ERROR: SPIN_DISTRIBUTION must be uniform, GWTC-5, or gaussian." >&2
        exit 2
        ;;
esac

case "$DETECTOR" in
    aLIGO_O4) DETECTOR_TAG="O4" ;;
    *) DETECTOR_TAG="${DETECTOR//[^[:alnum:]]/_}" ;;
esac
case "$ET_DETECTOR" in
    none) ET_TAG="" ;;
    ET_D) ET_TAG="ET" ;;
    *) ET_TAG="${ET_DETECTOR//[^[:alnum:]]/_}" ;;
esac

IFS=';' read -r -a BH_CASES <<< "$BH_DISTS"
M_MAX_TAGS=()
M_MIN_TAGS=()
CUSTOM_M_MIN=0
BETA_TAGS=()
for specification in "${BH_CASES[@]}"; do
    IFS=':' read -r m_min m_max beta <<< "$specification"
    [[ -n "$m_min" && -n "$m_max" && -n "$beta" ]] || {
        echo "ERROR: invalid BH_DISTS entry '$specification'." >&2
        exit 2
    }
    m_max_tag=$(tag_value "$m_max")
    beta_tag=$(tag_value "$beta")
    if [[ ! " ${M_MAX_TAGS[*]-} " =~ " $m_max_tag " ]]; then
        M_MAX_TAGS+=("$m_max_tag")
    fi
    M_MIN_TAGS+=("$(tag_value "$m_min")")
    if [[ "$m_min" != "5" ]]; then CUSTOM_M_MIN=1; fi
    BETA_TAGS+=("$beta_tag")
done
# Each min:max:beta entry has the same 64-by-64 f/mu grid as
# f_scan_grid() and mu_scan_grid() in run_detection_rate_task.py.
GRID_TOTAL_TASKS=$((${#BH_CASES[@]} * 64 * 64))
# An explicit smaller total is still allowed for a partial-grid test run.
TOTAL_TASKS="${TOTAL_TASKS:-$GRID_TOTAL_TASKS}"
if ! [[ "$TOTAL_TASKS" =~ ^[1-9][0-9]*$ ]]; then
    echo "ERROR: TOTAL_TASKS must be a positive integer." >&2
    exit 2
fi
if (( TOTAL_TASKS > GRID_TOTAL_TASKS )); then
    echo "ERROR: TOTAL_TASKS=$TOTAL_TASKS exceeds the selected grid size $GRID_TOTAL_TASKS." >&2
    echo "Unset TOTAL_TASKS to derive it automatically from BH_DISTS." >&2
    exit 2
fi
EXPECTED_COUNT="${EXPECTED_COUNT:-$TOTAL_TASKS}"
if [[ "$EXPECTED_COUNT" != "$TOTAL_TASKS" ]]; then
    echo "ERROR: EXPECTED_COUNT must equal TOTAL_TASKS=$TOTAL_TASKS." >&2
    exit 2
fi
M_MAX_JOINED=$(IFS=-; echo "${M_MAX_TAGS[*]}")
BETA_JOINED=$(IFS=-; echo "${BETA_TAGS[*]}")
if (( N_SAMPLES % 1000000 == 0 )); then
    SAMPLE_TAG="$((N_SAMPLES / 1000000))M"
else
    SAMPLE_TAG="$N_SAMPLES"
fi
if [[ "$R_MAX_MODEL" == "power_law" ]]; then
    RINF_TAG="rinfA$(tag_value "$R_INFL_A")B$(tag_value "$R_INFL_B")"
else
    RINF_TAG="rinfmsigma"
fi
SPIN_TAG="spin${SPIN_DISTRIBUTION//[^[:alnum:]]/}"
if [[ "$SPIN_DISTRIBUTION" == "gaussian" ]]; then
    SPIN_TAG+="_mu$(tag_value "$GAUSSIAN_SPIN_MEAN")_sigma$(tag_value "$GAUSSIAN_SPIN_SIGMA")"
fi
P0_TAG="p0$(tag_value "$P0")"
AGE_TAG=""
if [[ "$BH_AGE_MIN_YR" != "1e8" || "$BH_AGE_MAX_YR" != "1e10" ]]; then
    AGE_TAG="_agelog$(tag_value "$BH_AGE_MIN_YR")-$(tag_value "$BH_AGE_MAX_YR")yr"
fi
RUN_TAG="${MODEL_TAG}_${SAMPLE_TAG}_${DETECTOR_TAG}${ET_TAG:+_${ET_TAG}}_Mmax${M_MAX_JOINED}_beta${BETA_JOINED}_${P0_TAG}_xi$(tag_value "$XI")_${RINF_TAG}_${QC_TAG}_${SPIN_TAG}${AGE_TAG}_${P_MODE_TAG}"
if [[ "$CUSTOM_M_MIN" == 1 ]]; then
    RUN_TAG+="_Mmin$(IFS=-; echo "${M_MIN_TAGS[*]}")"
fi
if [[ "$MTOT_SOURCE_MIN" != "8" ]]; then
    RUN_TAG+="_Msrcmin$(tag_value "$MTOT_SOURCE_MIN")"
fi
if [[ -n "${RUN_SUFFIX:-}" ]]; then
    RUN_TAG+="_${RUN_SUFFIX}"
fi
OUTPUT_DIR="${OUTPUT_DIR:-$PROJECT/data/output/rates/det_run_${RUN_TAG}}"
SUMMARY_FILE="${SUMMARY_FILE:-$PROJECT/data/output/rates_summaries/det_run_summary_${RUN_TAG}.npz}"

# Slurm parses commas as --export separators, even inside a shell-quoted value.
for export_value in "$OUTPUT_DIR" "$SUMMARY_FILE" "$RESULTS_DIR" "$QC_TABLE" "$BH_DISTS"; do
    if [[ "$export_value" == *,* ]]; then
        echo "ERROR: Slurm export values cannot contain commas. Use semicolons between populations." >&2
        exit 2
    fi
done

if [[ -n "$QC_REBUILD_MODEL" ]]; then
    (
        LC_ALL=C
        output_name="${OUTPUT_DIR%/}"
        output_name="${output_name##*/}"
        summary_name="${SUMMARY_FILE##*/}"
        if (( ${#output_name} > 255 || ${#summary_name} > 255 )); then
            echo "ERROR: Rebuilt rate output names exceed 255 bytes. Shorten RUN_SUFFIX or set shorter output paths." >&2
            exit 2
        fi
    )
fi

cd "$PROJECT"
if [[ "${SUBMIT_DRY_RUN:-0}" != "1" ]]; then mkdir -p "$PROJECT/logs"; fi

if [[ ! -x "$PYTHON" ]]; then
    echo "ERROR: virtual-environment Python not found: $PYTHON" >&2
    exit 2
fi

WORKER_COUNT=$((WORKERS_PER_ARRAY * ARRAY_COUNT))
# A queued continuation can opt into a single throttle on clusters that
# accept IDs 0..995. Keep the inherited settings intact for the next scan.
array_width=$WORKERS_PER_ARRAY
array_limit=$ARRAY_CONCURRENCY
if [[ "$QC_REBUILD_MODEL" == legacy && -f "$GRID_ROOT/legacy_rate_single_array" ]] &&
   (( ARRAY_COUNT == 4 && WORKERS_PER_ARRAY == 249 && TOTAL_TASKS >= WORKER_COUNT )); then
    array_width=$WORKER_COUNT
    array_limit=$((ARRAY_COUNT * ARRAY_CONCURRENCY))
fi
# Build exactly the ranges that will be submitted, including a partial last
# array on a small run. Report capacity before returning from a dry run.
array_ranges=()
max_workers=0
for (( offset=0; offset<WORKER_COUNT && offset<TOTAL_TASKS; offset+=array_width )); do
    array_size=$((TOTAL_TASKS - offset))
    if (( array_size > array_width )); then array_size=$array_width; fi
    array_ranges+=("0-$((array_size - 1))%$array_limit")
    max_workers=$((max_workers + (array_size < array_limit ? array_size : array_limit)))
done
if ! [[ "$TASK_STRIDE" =~ ^(0|[1-9][0-9]*)$ ]] ||
   { (( TOTAL_TASKS > WORKER_COUNT && TASK_STRIDE != WORKER_COUNT )); } ||
   { (( TOTAL_TASKS <= WORKER_COUNT && TASK_STRIDE > 0 && TASK_STRIDE < TOTAL_TASKS )); }; then
    echo "ERROR: TASK_STRIDE=$TASK_STRIDE does not assign each of the $TOTAL_TASKS tasks to exactly one worker." >&2
    exit 2
fi

preflight=(
    --project-dir "$PROJECT" --results-dir "$RESULTS_DIR" --qc-table "$QC_TABLE"
    --n-samples "$N_SAMPLES" --n-batches "$N_BATCHES" --p0 "$P0" --xi "$XI"
    --population-model "$POPULATION_MODEL" --population-age-gyr "$POPULATION_AGE_GYR"
    --population-k "$POPULATION_K" --invalid-cloud-state-policy "$INVALID_CLOUD_STATE_POLICY"
    --cloud-response-q-policy "$CLOUD_RESPONSE_Q_POLICY"
    --bh-age-min-yr "$BH_AGE_MIN_YR" --bh-age-max-yr "$BH_AGE_MAX_YR"
    --spin-distribution "$SPIN_DISTRIBUTION" --gaussian-spin-mean "$GAUSSIAN_SPIN_MEAN"
    --gaussian-spin-sigma "$GAUSSIAN_SPIN_SIGMA" --probability-threshold "$PROBABILITY_THRESHOLD"
    --bh-dists "$BH_DISTS" --total-tasks "$TOTAL_TASKS"
    --detector "$DETECTOR" --et-detector "$ET_DETECTOR"
    --mtot-source-min "$MTOT_SOURCE_MIN" --mtot-source-max "$MTOT_SOURCE_MAX"
    --dl2-mtot-z-max "$DL2_MTOT_Z_MAX" --et-dl2-mtot-z-max "$ET_DL2_MTOT_Z_MAX"
    --r-max-model "$R_MAX_MODEL" --r-infl-A "$R_INFL_A" --r-infl-B "$R_INFL_B"
)
if [[ "$REQUIRE_P_LOW" == 1 ]]; then preflight+=(--require-p-low); fi
if [[ -n "$QC_REBUILD_MODEL" ]]; then preflight+=(--qc-rebuild-model "$QC_REBUILD_MODEL"); fi
if [[ "${SUBMIT_DRY_RUN:-0}" == 1 ]]; then
    "$PYTHON" "$launcher_dir/../scripts/run_detection_rate_task.py" "${preflight[@]}" --validate-scan-grid
else
    command -v sbatch >/dev/null || { echo "Missing sbatch. Use SUBMIT_DRY_RUN=1 to preview." >&2; exit 1; }
    source "$launcher_dir/submission_lock.sh"
    mkdir -p "$OUTPUT_DIR" "$(dirname "$SUMMARY_FILE")"
    OUTPUT_DIR=$(cd "$OUTPUT_DIR" && pwd -P)
    SUMMARY_FILE="$(cd "$(dirname "$SUMMARY_FILE")" && pwd -P)/${SUMMARY_FILE##*/}"
    summary_state="$(dirname "$SUMMARY_FILE")/.scan_submissions/${SUMMARY_FILE##*/}"
    mkdir -p "$summary_state"
    exec 9>> "$OUTPUT_DIR/.submission.lock"
    exec 8>> "$summary_state/lock"
    lock_submission 9 "$OUTPUT_DIR"
    lock_submission 8 "$SUMMARY_FILE"
    history="$OUTPUT_DIR/submitted.jobs"
    check_submission_history "$history"
    summary_binding="$summary_state/source"
    if [[ -f "$summary_binding" && $(cat "$summary_binding") != "$OUTPUT_DIR" ]]; then
        echo "ERROR: SUMMARY_FILE is assigned to a different rate scan in $summary_binding." >&2
        exit 2
    fi
    if [[ -e "$SUMMARY_FILE" && ! -f "$summary_binding" ]]; then
        echo "ERROR: SUMMARY_FILE already exists. Choose a separate path for this scan." >&2
        exit 2
    fi
    echo "Validating the angular kernels, cloud table and rate scan before submission..."
    SCAN_PLAN="$OUTPUT_DIR/scan_plan.json"
    "$PYTHON" "$PROJECT/scripts/run_detection_rate_task.py" "${preflight[@]}" --write-scan-plan "$SCAN_PLAN"
    if [[ ! -f "$summary_binding" ]]; then
        printf '%s\n' "$OUTPUT_DIR" > "$summary_binding.tmp"
        mv -- "$summary_binding.tmp" "$summary_binding"
    fi
fi

echo "Submitting $TOTAL_TASKS rate points:"
echo "  cases=${#BH_CASES[@]} grid_per_case=64x64 grid_total_tasks=$GRID_TOTAL_TASKS expected_count=$EXPECTED_COUNT"
echo "  angular_kernels=$RESULTS_DIR"
echo "  qc_table=$QC_TABLE qc_tag=$QC_TAG"
echo "  qc_table_variant=$QC_TABLE_VARIANT require_joint_fields=$REQUIRE_JOINT_FIELDS"
if [[ -n "$QC_REBUILD_MODEL" ]]; then
    echo "  qc_rebuild_model=$QC_REBUILD_MODEL"
fi
echo "  output_dir=$OUTPUT_DIR"
echo "  summary_file=$SUMMARY_FILE"
echo "  model=$MODEL_TAG"
echo "  n_samples=$N_SAMPLES"
echo "  n_batches=$N_BATCHES"
echo "  sampler=detection_rate_tot velocity_nodes=4 mass_strata=10"
echo "  mass_segregation_p0=$P0 definition=p_i=p0*M_i/MBH_MAX"
echo "  variance_correction_xi=$XI"
echo "  require_p_low=$REQUIRE_P_LOW probability_threshold=$PROBABILITY_THRESHOLD"
echo "  spin_distribution=$SPIN_DISTRIBUTION gaussian_spin_mean=$GAUSSIAN_SPIN_MEAN gaussian_spin_sigma=$GAUSSIAN_SPIN_SIGMA"
echo "  bh_age_distribution=log_uniform bh_age_min_yr=$BH_AGE_MIN_YR bh_age_max_yr=$BH_AGE_MAX_YR"
echo "  bh_dists=$BH_DISTS"
echo "  detectors=$DETECTOR,$ET_DETECTOR Mtot_source=$MTOT_SOURCE_MIN:$MTOT_SOURCE_MAX O4_Mtot_z_max=$DL2_MTOT_Z_MAX ET_Mtot_z_max=$ET_DL2_MTOT_Z_MAX"
echo "  r_max_model=$R_MAX_MODEL r_infl_A=$R_INFL_A r_infl_B=$R_INFL_B"
echo "  arrays=${#array_ranges[@]} workers_per_array=$array_width task_stride=$TASK_STRIDE"
echo "  per-array concurrency=$array_limit"
echo "  max_workers=$max_workers cpus_per_worker=$cpus_per_worker max_rate_cpus=$((max_workers * cpus_per_worker))"
echo "  rate_worker_memory=$worker_mem"
echo "  rate_prepare_memory=$prepare_mem"

if [[ "${SUBMIT_DRY_RUN:-0}" == "1" ]]; then
    echo "Submission dry run only; no jobs submitted."
    exit 0
fi

# The wrapper controls preparation and submission previews. These flags
# belong to direct worker or pack invocations, never to submitted scans.
unset PREPARE_INPUTS DRY_RUN TASK_OFFSET

worker_export="SCAN_PLAN=$SCAN_PLAN,TOTAL_TASKS=$TOTAL_TASKS,N_SAMPLES=$N_SAMPLES,N_BATCHES=$N_BATCHES,P0=$P0,REQUIRE_P_LOW=$REQUIRE_P_LOW,PROBABILITY_THRESHOLD=$PROBABILITY_THRESHOLD,SPIN_DISTRIBUTION=$SPIN_DISTRIBUTION,GAUSSIAN_SPIN_MEAN=$GAUSSIAN_SPIN_MEAN,GAUSSIAN_SPIN_SIGMA=$GAUSSIAN_SPIN_SIGMA,BH_AGE_MIN_YR=$BH_AGE_MIN_YR,BH_AGE_MAX_YR=$BH_AGE_MAX_YR,RESULTS_DIR=$RESULTS_DIR,QC_TABLE=$QC_TABLE,OUTPUT_DIR=$OUTPUT_DIR,DETECTOR=$DETECTOR,ET_DETECTOR=$ET_DETECTOR,R_MAX_MODEL=$R_MAX_MODEL,R_INFL_A=$R_INFL_A,R_INFL_B=$R_INFL_B,BH_DISTS=$BH_DISTS,MTOT_SOURCE_MIN=$MTOT_SOURCE_MIN,MTOT_SOURCE_MAX=$MTOT_SOURCE_MAX,DL2_MTOT_Z_MAX=$DL2_MTOT_Z_MAX,ET_DL2_MTOT_Z_MAX=$ET_DL2_MTOT_Z_MAX"

prepare_job_id=""
if [[ "$SUBMIT_PREPARE_JOB" == "1" ]]; then
    record_submission "$history" prepare "${SBATCH_OPTIONS[@]}" \
        --array=0-0 --cpus-per-task="$cpus_per_worker" --mem="$prepare_mem" --output="$PROJECT/logs/%x_%A_%a.log" \
        --export="ALL,PREPARE_INPUTS=1,TASK_OFFSET=0,TASK_STRIDE=0,$worker_export" \
        "$PROJECT/cluster/launch_detection_rates.slurm"
    prepare_job_id=$SUBMITTED_JOB_ID
    echo "submitted shared-input preparation job_id=$prepare_job_id"
fi

job_ids=()
for array_index in "${!array_ranges[@]}"; do
    offset=$((array_index * array_width))
    array_range="${array_ranges[array_index]}"

    sbatch_args=("${SBATCH_OPTIONS[@]}" --array="$array_range" --cpus-per-task="$cpus_per_worker" --mem="$worker_mem"
                 --output="$PROJECT/logs/%x_%A_%a.log")
    if [[ -n "$prepare_job_id" ]]; then
        sbatch_args+=(--dependency="afterok:$prepare_job_id" --kill-on-invalid-dep=yes)
    fi
    record_submission "$history" array "${sbatch_args[@]}" \
        --export="ALL,TASK_OFFSET=$offset,TASK_STRIDE=$TASK_STRIDE,$worker_export" \
        "$PROJECT/cluster/launch_detection_rates.slurm"
    job_id=$SUBMITTED_JOB_ID
    job_ids+=("$job_id")
    echo "submitted offset=$offset array=$array_range job_id=$job_id"
done

dependency=$(IFS=:; echo "${job_ids[*]}")
record_submission "$history" pack "${SBATCH_OPTIONS[@]}" --kill-on-invalid-dep=yes \
    --dependency="afterok:$dependency" \
    --output="$PROJECT/logs/%x_%j.log" \
    --export="ALL,OUTPUT_DIR=$OUTPUT_DIR,SUMMARY_FILE=$SUMMARY_FILE,SCAN_PLAN=$SCAN_PLAN,EXPECTED_COUNT=$EXPECTED_COUNT" \
    "$PROJECT/cluster/pack_detection_scan_summary.slurm"
pack_job_id=$SUBMITTED_JOB_ID

echo "submitted pack job_id=$pack_job_id dependency=afterok:$dependency"
echo "summary will be written to: $SUMMARY_FILE"


# Submit only one lightweight continuation, not the remaining scan arrays.
# It becomes runnable only after the archive has been packed successfully.
if [[ -n "${SUITE_NEXT_CASES:-}" ]]; then
    read -r -a next_cases <<< "$SUITE_NEXT_CASES"
    record_submission "$history" continuation "${SBATCH_OPTIONS[@]}" \
        --job-name=cloud_rates_suite_next \
        --nodes=1 --ntasks=1 --cpus-per-task=1 --mem=2G --time=00:30:00 \
        --dependency="afterok:$pack_job_id" --kill-on-invalid-dep=yes \
        --chdir="$PROJECT" --output="$PROJECT/logs/%x_%j.log" \
        --export=ALL \
        "$PROJECT/cluster/launch_suite.sh" "${next_cases[@]}"
    continuation_job_id=$SUBMITTED_JOB_ID
    echo "submitted suite continuation job_id=$continuation_job_id dependency=afterok:$pack_job_id"
fi

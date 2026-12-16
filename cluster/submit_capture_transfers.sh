#!/bin/bash

# Submit the authoritative combined transfer scan. Each of the 32 array
# elements computes all observables and both channels for one (state, alpha,
# q) combination, using the full inclination grid and eight omega values.
# The scan stops only at the small-yp energy/GW boundary. It records high-P
# points instead of stopping, so one downstream rate table supports both
# perturbative-cut and no-cut comparisons.
# At most 28 tasks run together: 28 * 8 CPUs = 224 CPUs. By default, one
# `afterok` job then converts the signed total energy into enhancement kernels
# at alpha_ref=0.05 (211) and 0.1 (322). Set SUBMIT_ENHANCEMENTS=0 to omit it.
#
# For an old single-observable submission, explicitly use for example:
#   CAPTURE_SCAN_MODE=legacy CAPTURE_OBSERVABLE=energy \
#       bash submit_capture_transfers.sh b2b

set -euo pipefail
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PROJECT="${PROJECT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
export PROJECT
cd "$PROJECT"

WORKER="$SCRIPT_DIR/launch_capture_transfers.slurm"
MODE="${1:-all}"
SCAN_MODE="${CAPTURE_SCAN_MODE:-combined}"

if [[ "$SCAN_MODE" == "combined" ]]; then
    if [[ "$MODE" != "all" ]]; then
        echo "ERROR: combined mode always computes both channels; use mode 'all'." >&2
        exit 2
    fi

    CPUS_PER_TASK="${CPUS_PER_TASK:-8}"
    MAX_RUNNING="${MAX_RUNNING:-28}"
    MAX_TOTAL_CPUS="${MAX_TOTAL_CPUS:-224}"
    ARRAY_INDICES="${ARRAY_INDICES:-0-31}"
    CAPTURE_OVERWRITE="${CAPTURE_OVERWRITE:-1}"
    PARTITIONS="${PARTITIONS:-}"
    TIME_LIMIT="${TIME_LIMIT:-7-00:00:00}"
    PROJECT="${PROJECT:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}}"
    PYTHON="${PYTHON:-$PROJECT/.venv/bin/python}"
    RESULTS_DIR="${RESULTS_DIR:-$PROJECT/data/output/transfers}"
    SUBMIT_ENHANCEMENTS="${SUBMIT_ENHANCEMENTS:-1}"
    TASK_COUNT=32

    for value_name in CPUS_PER_TASK MAX_RUNNING MAX_TOTAL_CPUS; do
        value="${!value_name}"
        if [[ ! "$value" =~ ^[1-9][0-9]*$ ]]; then
            echo "ERROR: $value_name must be a positive integer, got '$value'." >&2
            exit 2
        fi
    done
    if [[ "$CAPTURE_OVERWRITE" != "0" && "$CAPTURE_OVERWRITE" != "1" ]]; then
        echo "ERROR: CAPTURE_OVERWRITE must be 0 or 1." >&2
        exit 2
    fi
    if [[ "$SUBMIT_ENHANCEMENTS" != "0" && "$SUBMIT_ENHANCEMENTS" != "1" ]]; then
        echo "ERROR: SUBMIT_ENHANCEMENTS must be 0 or 1." >&2
        exit 2
    fi
    if [[ ! "$ARRAY_INDICES" =~ ^[0-9,-]+$ ]]; then
        echo "ERROR: ARRAY_INDICES must contain only array indices/ranges." >&2
        exit 2
    fi
    if [[ ! -x "$PYTHON" ]]; then
        echo "ERROR: virtual-environment Python not found: $PYTHON" >&2
        exit 2
    fi
    if (( MAX_RUNNING > TASK_COUNT )); then
        MAX_RUNNING=$TASK_COUNT
    fi
    requested_max_cpus=$((MAX_RUNNING * CPUS_PER_TASK))
    if (( requested_max_cpus > MAX_TOTAL_CPUS )); then
        echo "ERROR: configuration may request $requested_max_cpus CPUs, above MAX_TOTAL_CPUS=$MAX_TOTAL_CPUS." >&2
        exit 2
    fi

    mkdir -p "$PROJECT/logs"
    ARRAY_SPEC="${ARRAY_INDICES}%${MAX_RUNNING}"

    echo "Submission mode: combined"
    echo "Full grid: 32 tasks = 2 states * 2 alphas/state * 8 q values"
    echo "Observable/channel: all/both"
    echo "Array: $ARRAY_SPEC"
    echo "Partitions: $PARTITIONS"
    echo "Time limit: $TIME_LIMIT"
    echo "Results directory: $RESULTS_DIR"
    echo "Overwrite existing tables: $CAPTURE_OVERWRITE"
    echo "Submit dependent enhancement generation: $SUBMIT_ENHANCEMENTS"
    echo "Stopping policy: energy/GW only; P_total is saved but does not stop"
    echo "Maximum requested concurrency: $requested_max_cpus CPUs"

    combined_job=$(
        sbatch --parsable \
            --job-name=cloud_combined \
            ${PARTITIONS:+--partition="$PARTITIONS"} \
            --time="$TIME_LIMIT" \
            --array="$ARRAY_SPEC" \
            --cpus-per-task="$CPUS_PER_TASK" \
            --export="ALL,CAPTURE_SCAN_MODE=combined,CAPTURE_CPUS_PER_TASK=$CPUS_PER_TASK,CAPTURE_OVERWRITE=$CAPTURE_OVERWRITE,PROJECT=$PROJECT,RESULTS_DIR=$RESULTS_DIR" \
            "$WORKER"
    )
    echo "Submitted combined array job: $combined_job"
    enhancement_job=""
    if [[ "$SUBMIT_ENHANCEMENTS" == "1" ]]; then
        dependency_id="${combined_job%%;*}"
        enhancement_args=(
            "$PYTHON" -u "$PROJECT/scripts/generate_enhancement.py"
            --results-dir "$RESULTS_DIR"
            --states 211 322
            --q 0.001 0.01 0.1 0.2 0.3 0.5 0.7 1
            --alpha-ref-211 0.05
            --alpha-ref-322 0.1
            --probability-threshold 0.1
            --overwrite
        )
        printf -v enhancement_command " %q" "${enhancement_args[@]}"
        printf -v quoted_project "%q" "$PROJECT"
        enhancement_job=$(
            sbatch --parsable \
                --job-name=cloud_enhancements \
                ${PARTITIONS:+--partition="$PARTITIONS"} \
                --time=01:00:00 \
                --dependency="afterok:$dependency_id" \
                --nodes=1 \
                --ntasks=1 \
                --cpus-per-task=1 \
                --mem=4G \
                --output="$PROJECT/logs/%x_%j.log" \
                --wrap="cd $quoted_project &&$enhancement_command"
        )
        echo "Submitted dependent enhancement job: $enhancement_job"
    fi
    echo "Monitor with:"
    echo "  sqcpu $combined_job"
    if [[ -n "$enhancement_job" ]]; then
        echo "  squeue -j ${enhancement_job%%;*}"
    fi
    exit 0
fi

if [[ "$SCAN_MODE" != "legacy" ]]; then
    echo "ERROR: CAPTURE_SCAN_MODE must be combined or legacy, got '$SCAN_MODE'." >&2
    exit 2
fi

OBSERVABLE="${CAPTURE_OBSERVABLE:-energy}"

case "$OBSERVABLE" in
    probability|transition_probability|dP|dp)
        OBSERVABLE=probability
        N_Q=3
        DEFAULT_B2B_CPUS=16
        DEFAULT_B2F_CPUS=16
        DEFAULT_B2B_MAX_RUNNING=8
        DEFAULT_B2F_MAX_RUNNING=8
        DEFAULT_CAPTURE_OVERWRITE=1
        ;;
    energy|dE|de)
        OBSERVABLE=energy
        N_Q=5
        DEFAULT_B2B_CPUS=8
        DEFAULT_B2F_CPUS=8
        DEFAULT_B2B_MAX_RUNNING=12
        DEFAULT_B2F_MAX_RUNNING=20
        DEFAULT_CAPTURE_OVERWRITE=0
        ;;
    angular_momentum|dLz|dlz)
        OBSERVABLE=angular_momentum
        N_Q=5
        DEFAULT_B2B_CPUS=8
        DEFAULT_B2F_CPUS=8
        DEFAULT_B2B_MAX_RUNNING=12
        DEFAULT_B2F_MAX_RUNNING=20
        DEFAULT_CAPTURE_OVERWRITE=0
        ;;
    *)
        echo "ERROR: unsupported CAPTURE_OBSERVABLE=$OBSERVABLE." >&2
        exit 2
        ;;
esac

# Defaults can be overridden at submission time without editing this file.
# Keep CPU increases evidence-based: benchmark representative tasks first.
B2B_CPUS="${B2B_CPUS:-$DEFAULT_B2B_CPUS}"
B2F_CPUS="${B2F_CPUS:-$DEFAULT_B2F_CPUS}"
B2B_MAX_RUNNING="${B2B_MAX_RUNNING:-$DEFAULT_B2B_MAX_RUNNING}"
B2F_MAX_RUNNING="${B2F_MAX_RUNNING:-$DEFAULT_B2F_MAX_RUNNING}"
MAX_TOTAL_CPUS="${MAX_TOTAL_CPUS:-256}"
# Replace the previously generated, physically invalid probability tables.
# Set CAPTURE_OVERWRITE=0 in a later run to restore checkpoint/skip behavior.
CAPTURE_OVERWRITE="${CAPTURE_OVERWRITE:-$DEFAULT_CAPTURE_OVERWRITE}"
PARTITIONS="${PARTITIONS:-}"
# A job has one time limit across its partition list; choose a value
# accepted by every requested partition.
TIME_LIMIT="${TIME_LIMIT:-7-00:00:00}"

case "$MODE" in
    all|b2b|b2f) ;;
    *)
        echo "Usage: $0 [all|b2b|b2f]" >&2
        exit 2
        ;;
esac

for value_name in \
    B2B_CPUS B2F_CPUS B2B_MAX_RUNNING B2F_MAX_RUNNING MAX_TOTAL_CPUS; do
    value="${!value_name}"
    if [[ ! "$value" =~ ^[1-9][0-9]*$ ]]; then
        echo "ERROR: $value_name must be a positive integer, got '$value'." >&2
        exit 2
    fi
done
if [[ "$CAPTURE_OVERWRITE" != "0" && "$CAPTURE_OVERWRITE" != "1" ]]; then
    echo "ERROR: CAPTURE_OVERWRITE must be 0 or 1." >&2
    exit 2
fi

# Each state has two alpha values. The worker mapping places b2b and b2f in
# disjoint blocks of 2*N_Q tasks, with q varying fastest.
CHANNEL_BLOCK=$((2 * N_Q))
STATE_BLOCK=$((2 * CHANNEL_BLOCK))
TASKS_PER_CHANNEL=$((2 * CHANNEL_BLOCK))
b2b_running=$B2B_MAX_RUNNING
b2f_running=$B2F_MAX_RUNNING
if (( b2b_running > TASKS_PER_CHANNEL )); then
    b2b_running=$TASKS_PER_CHANNEL
fi
if (( b2f_running > TASKS_PER_CHANNEL )); then
    b2f_running=$TASKS_PER_CHANNEL
fi
B2B_TASKS="0-$((CHANNEL_BLOCK - 1)),$STATE_BLOCK-$((STATE_BLOCK + CHANNEL_BLOCK - 1))%${b2b_running}"
B2F_TASKS="$CHANNEL_BLOCK-$((2 * CHANNEL_BLOCK - 1)),$((STATE_BLOCK + CHANNEL_BLOCK))-$((2 * STATE_BLOCK - 1))%${b2f_running}"

# Validate the actual maximum before contacting Slurm. A concurrency cap larger
# than the number of array elements cannot increase the allocated CPU count.
b2b_max_cpus=$((b2b_running * B2B_CPUS))
b2f_max_cpus=$((b2f_running * B2F_CPUS))
case "$MODE" in
    all) requested_max_cpus=$((b2b_max_cpus + b2f_max_cpus)) ;;
    b2b) requested_max_cpus=$b2b_max_cpus ;;
    b2f) requested_max_cpus=$b2f_max_cpus ;;
esac
if (( requested_max_cpus > MAX_TOTAL_CPUS )); then
    echo "ERROR: configuration may request $requested_max_cpus CPUs, above MAX_TOTAL_CPUS=$MAX_TOTAL_CPUS." >&2
    exit 2
fi

mkdir -p "$PROJECT/logs"

echo "Submission mode: $MODE"
echo "Observable: $OBSERVABLE"
echo "Partitions: $PARTITIONS"
echo "Time limit: $TIME_LIMIT"
echo "Overwrite existing tables: $CAPTURE_OVERWRITE"
echo "Maximum requested concurrency: $requested_max_cpus CPUs"

submitted_jobs=()

if [[ "$MODE" == "all" || "$MODE" == "b2b" ]]; then
    echo "Submitting b2b array: $B2B_CPUS CPUs/task, indices $B2B_TASKS"
    b2b_job=$(
        sbatch --parsable \
            --job-name=cloud_b2b \
            ${PARTITIONS:+--partition="$PARTITIONS"} \
            --time="$TIME_LIMIT" \
            --array="$B2B_TASKS" \
            --cpus-per-task="$B2B_CPUS" \
            --export="ALL,CAPTURE_SCAN_MODE=legacy,CAPTURE_CPUS_PER_TASK=$B2B_CPUS,CAPTURE_OBSERVABLE=$OBSERVABLE,CAPTURE_OVERWRITE=$CAPTURE_OVERWRITE" \
            "$WORKER"
    )
    echo "Submitted b2b array job: $b2b_job"
    submitted_jobs+=("b2b:$b2b_job")
fi

if [[ "$MODE" == "all" || "$MODE" == "b2f" ]]; then
    echo "Submitting b2f array: $B2F_CPUS CPUs/task, indices $B2F_TASKS"
    if ! b2f_job=$(
        sbatch --parsable \
            --job-name=cloud_b2f \
            ${PARTITIONS:+--partition="$PARTITIONS"} \
            --time="$TIME_LIMIT" \
            --array="$B2F_TASKS" \
            --cpus-per-task="$B2F_CPUS" \
            --export="ALL,CAPTURE_SCAN_MODE=legacy,CAPTURE_CPUS_PER_TASK=$B2F_CPUS,CAPTURE_OBSERVABLE=$OBSERVABLE,CAPTURE_OVERWRITE=$CAPTURE_OVERWRITE" \
            "$WORKER"
    ); then
        if [[ ${#submitted_jobs[@]} -gt 0 ]]; then
            echo "ERROR: b2f submission failed; earlier submissions remain active." >&2
        else
            echo "ERROR: b2f submission failed." >&2
        fi
        exit 1
    fi
    echo "Submitted b2f array job: $b2f_job"
    submitted_jobs+=("b2f:$b2f_job")
fi

echo
echo "Monitor with:"
for submitted in "${submitted_jobs[@]}"; do
    channel=${submitted%%:*}
    job_id=${submitted#*:}
    echo "  sqcpu $job_id  # $channel"
done

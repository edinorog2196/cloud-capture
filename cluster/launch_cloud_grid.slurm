#!/bin/bash
#SBATCH --job-name=cloud-qc
#SBATCH --time=4-00:00:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --array=0-479%60
#SBATCH --output=logs/%x_%A_%a.log
set -euo pipefail

# Run "bash cluster/launch_cloud_grid.slurm submit [both|legacy|corrected|historical]".
# Run "GRID_ROOT=/path/to/full/grid bash cluster/launch_cloud_grid.slurm recover-legacy".
# A direct sbatch invocation still runs the prepared GRID array.
PROJECT=${PROJECT:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}}
cd "$PROJECT"
PROJECT=$PWD
PYTHON=${PYTHON:-${VENV:-$PROJECT/.venv}/bin/python}
export PROJECT PYTHON
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
grid_cli=("$PYTHON" -u scripts/cloud_grid.py)
root=${GRID_ROOT:-$PROJECT/data/output/qc_rebuild_v5_15gyr}
action=${1:-worker}

case "$action" in
    worker)
        grid=${2:-${GRID:-$root/legacy}}
        exec "${grid_cli[@]}" run-shard "$grid" "${SLURM_ARRAY_TASK_ID:?Missing Slurm array index}" "${@:3}"
        ;;
    pack)
        exec "${grid_cli[@]}" publish "${2:?Missing grid}" "${3:?Missing download directory}"
        ;;
    recovery-worker)
        exec "$PYTHON" -u scripts/cloud_grid_recovery.py worker "${2:?Missing legacy grid}"
        ;;
    recovery-pack)
        exec "$PYTHON" -u scripts/cloud_grid_recovery.py publish "${2:?Missing legacy grid}" "${3:?Missing download directory}"
        ;;
    balanced)
        exec bash "$PROJECT/cluster/launch_balanced_cloud_grid.sh" "${2:-legacy}"
        ;;
    pilot-then-full)
        exec bash "$PROJECT/cluster/launch_balanced_cloud_grid.sh" pilot-then-full "${2:-legacy}"
        ;;
    recover-legacy)
        if [[ $# != 1 || -z ${GRID_ROOT:-} || ${QC_PILOT:-0} != 0 ]]; then
            echo "Set GRID_ROOT explicitly to the existing full production grid and use recover-legacy with QC_PILOT=0." >&2
            exit 2
        fi
        models=(legacy)
        ;;
    submit)
        case "${2:-legacy}" in
            both) models=(legacy corrected) ;;
            legacy|corrected|historical) models=("${2:-legacy}") ;;
            *) echo "Choose both, legacy, corrected or historical." >&2; exit 2 ;;
        esac
        ;;
    *) echo "Use submit, balanced, pilot-then-full or recover-legacy." >&2; exit 2 ;;
esac

shards=${QC_SHARDS:-480}
concurrency=${QC_CONCURRENCY:-60}
worker_mem=${QC_WORKER_MEM:-4G}
worker_time=${QC_WORKER_TIME:-4-00:00:00}
pack_time=${QC_PACK_TIME:-12:00:00}
pack_mem=${QC_PACK_MEM:-16G}
pilot=${QC_PILOT:-0}
dry_run=${SUBMIT_DRY_RUN:-0}
if [[ $action == recover-legacy ]]; then
    concurrency=${QC_WORKERS:-32}
    if ! [[ $concurrency =~ ^[1-9][0-9]{0,3}$ && $dry_run =~ ^[01]$ &&
            ${QC_EXPECT_FAILED:-0} =~ ^(0|[1-9][0-9]*)$ ]]; then
        echo "QC_WORKERS must be positive, QC_EXPECT_FAILED nonnegative, and SUBMIT_DRY_RUN 0 or 1." >&2
        exit 2
    fi
    root=$("$PYTHON" -B -c 'import os, sys; print(os.path.realpath(sys.argv[1]))' "$root")
    if [[ ${GRID_ROOT%/} == *_pilot || $root == *_pilot || ! -f $root/legacy/manifest.json ]]; then
        echo "Expected an existing full production grid with a legacy manifest at $root." >&2
        exit 2
    fi
else
    if ! [[ $shards =~ ^[1-9][0-9]{0,3}$ && $concurrency =~ ^[1-9][0-9]{0,3}$ &&
            $pilot =~ ^[01]$ && $dry_run =~ ^[01]$ ]]; then
        echo "QC_SHARDS and QC_CONCURRENCY must be positive integers. QC_PILOT and SUBMIT_DRY_RUN take 0 or 1." >&2
        exit 2
    fi
    prepare=(--shards "$shards" --t-max-gyr 15)
    if [[ $pilot == 1 ]]; then
        root="${root}_pilot"
        prepare+=(--pilot)
    fi
    root=$("$PYTHON" -B -c 'import os, sys; print(os.path.abspath(sys.argv[1]))' "$root")
fi
launcher="$PROJECT/cluster/launch_cloud_grid.slurm"
source "$PROJECT/cluster/slurm_mail.sh"
configure_slurm_mail "$PROJECT/cluster/mail.conf"
options=("${SBATCH_OPTIONS[@]}" --chdir="$PROJECT" --output="$PROJECT/logs/%x_%A_%a.log" --export=ALL)
python_cli=("$PYTHON")
if [[ $dry_run == 1 ]]; then
    # Retain the same compiled manifest arithmetic, with all Numba cache
    # writes isolated from the checkout and the requested grid.
    preview_cache=$(mktemp -d "${TMPDIR:-/tmp}/cloud-grid-preview.XXXXXXXX")
    trap 'rm -rf -- "$preview_cache"' EXIT
    export NUMBA_CACHE_DIR="$preview_cache"
    export NUMBA_CACHE_LOCATOR_CLASSES=UserProvidedCacheLocator
    python_cli+=(-B)
    grid_cli=("${python_cli[@]}" -u scripts/cloud_grid.py)
else
    command -v sbatch >/dev/null || { echo "Missing sbatch. Use SUBMIT_DRY_RUN=1 to preview." >&2; exit 1; }
    mkdir -p "$root" "$PROJECT/logs"
    source "$PROJECT/cluster/submission_lock.sh"
    exec 9>> "$root/.submission.lock"
    lock_submission 9 "$root"
fi

# Check both manifests and the Auger input before queuing either model.
counts=()
for model in "${models[@]}"; do
    grid="$root/$model"
    history="$grid/submitted.jobs"
    if [[ $dry_run == 0 ]]; then check_submission_history "$history"; fi
    if [[ $action == recover-legacy ]]; then
        plan=("${python_cli[@]}" -u scripts/cloud_grid_recovery.py plan "$grid")
        if [[ $dry_run == 1 ]]; then plan+=(--dry-run); fi
        count=$("${plan[@]}")
        if ! [[ $count =~ ^(0|[1-9][0-9]*)$ ]]; then
            echo "Invalid failed-case count from legacy recovery plan: $count" >&2
            exit 1
        fi
        if [[ -n ${QC_EXPECT_FAILED:-} && $count != "$QC_EXPECT_FAILED" ]]; then
            echo "Expected $QC_EXPECT_FAILED failed legacy cases, found $count." >&2
            exit 1
        fi
        if [[ $count == 0 ]]; then
            echo "No failed legacy cases to recover."
            exit 0
        fi
        counts+=("$count")
        continue
    fi
    model_options=("${prepare[@]}")
    if [[ $model == corrected ]]; then
        # Verify the trusted input before unpickling it. Pin the same bytes
        # in the manifest so resumed jobs cannot mix channel calculations.
        "${python_cli[@]}" scripts/data_io.py check-inputs --group evolution
        "${python_cli[@]}" -c 'import sys; sys.path.insert(0, "scripts"); from cloud_evolution import load_channels; load_channels()'
        model_options+=(--pin-channels)
    fi
    if [[ $dry_run == 1 ]]; then
        count=$("${grid_cli[@]}" prepare "$grid" --model "$model" "${model_options[@]}" --dry-run)
    else
        "${grid_cli[@]}" prepare "$grid" --model "$model" "${model_options[@]}"
        count=$("$PYTHON" -c 'import json, sys; print(json.load(open(sys.argv[1]))["shards"])' "$grid/manifest.json")
    fi
    counts+=("$count")
done
job_slots=0
for index in "${!models[@]}"; do
    model=${models[index]}
    grid="$root/$model"
    count=${counts[index]}
    job_slots=$((job_slots + count + 1))
    limit=$(( concurrency < count ? concurrency : count ))
    if [[ $action == recover-legacy ]]; then
        array_name=qc-repair-legacy
        pack_name=qc-repair-pack-legacy
        worker_args=(recovery-worker "$grid")
        pack_action=recovery-pack
        units=cases
    else
        array_name="qc-$model"
        pack_name="qc-pack-$model"
        worker_args=(worker "$grid" --retry-failed)
        pack_action=pack
        units=shards
    fi
    array=(--job-name="$array_name" --cpus-per-task=1 --time="$worker_time" --mem="$worker_mem"
           --array="0-$((count-1))%$limit" "$launcher" "${worker_args[@]}")
    if [[ $dry_run == 1 ]]; then
        printf '%q ' sbatch "${options[@]}" "${array[@]}"
        printf '\n'
        job_id=ARRAY_ID
    else
        record_submission "$grid/submitted.jobs" array "${options[@]}" "${array[@]}"
        job_id=$SUBMITTED_JOB_ID
        echo "$model array $job_id ($count $units)"
    fi
    # Override the worker array directive with exactly one dependent pack task.
    merge=(--job-name="$pack_name" --cpus-per-task=2 --dependency="afterok:$job_id" --kill-on-invalid-dep=yes
           --array=0-0 --mem="$pack_mem" --time="$pack_time" "$launcher" "$pack_action" "$grid" "$root/download")
    if [[ $dry_run == 1 ]]; then
        printf '%q ' sbatch "${options[@]}" "${merge[@]}"
        printf '\n'
    else
        record_submission "$grid/submitted.jobs" merge "${options[@]}" "${merge[@]}"
        pack_id=$SUBMITTED_JOB_ID
        echo "$model merge $pack_id after array $job_id"
    fi
done
echo "Slurm job slots: $job_slots"
echo "Download directory: $root/download"

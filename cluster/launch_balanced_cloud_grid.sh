#!/bin/bash
set -euo pipefail

case "${1:-legacy}" in
    pilot-then-full)
        selection=${2:-legacy}
        case "$selection" in
            both) models=(legacy corrected) ;;
            legacy|corrected) models=("$selection") ;;
            *) echo "Choose both, legacy or corrected." >&2; exit 2 ;;
        esac
        QC_PILOT=1 bash "${BASH_SOURCE[0]}" "$selection"
        pilot_root="${GRID_ROOT:-$PWD/data/output/qc_rebuild_v5_15gyr}_pilot"
        pack_ids=()
        for model in "${models[@]}"; do
            if [[ ${SUBMIT_DRY_RUN:-0} == 1 ]]; then
                pack_ids+=("PILOT_PACK_$model")
            else
                id=$(awk '$1 == "pack" {id=$2} END {print id}' "$pilot_root/$model/submitted.jobs")
                [[ $id =~ ^[0-9]+$ ]] || { echo "Missing $model pilot pack job ID." >&2; exit 1; }
                pack_ids+=("$id")
            fi
        done
        QC_PILOT=0 exec bash "${BASH_SOURCE[0]}" "$selection" "${pack_ids[@]}"
        ;;
    worker|pack)
        action=$1
        project=$2
        shift 2
        cd "$project"
        export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
        if [[ $action == worker ]]; then
            exec "$PYTHON" -u "$1" worker "$2"
        fi
        exec "$PYTHON" -u scripts/cloud_grid.py publish "$1" "$2"
        ;;
    both) models=(legacy corrected) ;;
    legacy|corrected) models=("${1:-legacy}") ;;
    *) echo "Usage: bash $0 [both|legacy|corrected]" >&2; exit 2 ;;
esac

# Run from the project root. The Slurm copy of this script receives absolute
# paths because Slurm executes it from its own spool.
project=$PWD
[[ -f scripts/cloud_grid.py && -f cluster/submission_lock.sh ]] || {
    echo "Launch from the cloud-capture root." >&2
    exit 2
}
launcher="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/$(basename "${BASH_SOURCE[0]}")"
scheduler="$project/scripts/cloud_grid_schedule.py"
PYTHON=${PYTHON:-"$project/.venv/bin/python"}
export PYTHON

root=${GRID_ROOT:-"$project/data/output/qc_rebuild_v5_15gyr"}
previous=${QC_TIMING_ROOT:-}
shards=${QC_MICROSHARDS:-1920}
workers=${QC_WORKERS:-${QC_CONCURRENCY:-120}}
pilot=${QC_PILOT:-1}
preview=${SUBMIT_DRY_RUN:-0}
[[ $shards =~ ^[1-9][0-9]{0,4}$ && $workers =~ ^[1-9][0-9]{0,2}$ &&
    $pilot =~ ^[01]$ && $preview =~ ^[01]$ ]] || {
    echo "Set positive QC_MICROSHARDS and QC_WORKERS and use 0 or 1 for QC_PILOT and SUBMIT_DRY_RUN." >&2
    exit 2
}
prepare=(--shards "$shards" --t-max-gyr 15)
dependency=()
if (( $# > 1 )); then
    shift
    for id in "$@"; do
        if ! [[ $id =~ ^[0-9]+$ || ( $preview == 1 && $id =~ ^PILOT_PACK_(legacy|corrected)$ ) ]]; then
            echo "Invalid pilot dependency." >&2
            exit 2
        fi
    done
    pack_jobs=$(IFS=:; printf '%s' "$*")
    dependency=(--dependency="afterok:$pack_jobs" --kill-on-invalid-dep=yes)
fi
if [[ $pilot == 1 ]]; then
    root=${root}_pilot
    prepare+=(--pilot)
elif [[ -n $previous ]]; then
    prepare+=(--timing-root "$previous")
fi
root=$("$PYTHON" -c 'from pathlib import Path; import sys; print(Path(sys.argv[1]).resolve())' "$root")
source "$project/cluster/slurm_mail.sh"
configure_slurm_mail "$project/cluster/mail.conf"
options=("${SBATCH_OPTIONS[@]}" --chdir="$project" --output="$project/logs/%x_%A_%a.log" --export=ALL)
grid_cli=("$PYTHON" -B -u scripts/cloud_grid.py)
if [[ $preview == 1 ]]; then
    preview_cache=$(mktemp -d "${TMPDIR:-/tmp}/cloud-grid-balanced-preview.XXXXXXXX")
    trap 'rm -rf -- "$preview_cache"' EXIT
    export NUMBA_CACHE_DIR=$preview_cache NUMBA_CACHE_LOCATOR_CLASSES=UserProvidedCacheLocator
else
    command -v sbatch >/dev/null
    mkdir -p "$root" "$project/logs"
    source cluster/submission_lock.sh
    exec 9>>"$root/.submission.lock"
    lock_submission 9 "$root"
fi

limits=()
slots=0
for model in "${models[@]}"; do
    directory=$root/$model
    timing=()
    if [[ $pilot == 0 && -n $previous && -f $previous/$model/manifest.json ]]; then
        timing=(--previous "$previous/$model")
    fi
    if [[ $preview == 0 ]]; then
        check_submission_history "$directory/submitted.jobs"
        if [[ ! -f $directory/schedule.json ]] &&
            compgen -G "$directory/shard_*.h5" >/dev/null; then
            echo "Choose a fresh schedule root. Existing checkpoints at $directory." >&2
            exit 2
        fi
    fi
    model_prepare=("${prepare[@]}")
    if [[ $model == corrected ]]; then
        "$PYTHON" -B scripts/data_io.py check-inputs --group evolution
        model_prepare+=(--pin-channels)
    fi
    count=$("${grid_cli[@]}" prepare "$directory" --model "$model" "${model_prepare[@]}" --dry-run)
    limit=$((count < workers ? count : workers))
    limits+=("$limit")
    slots=$((slots + limit + 1))
    if [[ $preview == 0 ]]; then
        "${grid_cli[@]}" prepare "$directory" --model "$model" "${model_prepare[@]}"
        "$PYTHON" -B "$scheduler" plan "$directory" ${timing[@]+"${timing[@]}"}
    fi
done
if ((slots >= 1000)); then
    echo "The requested arrays and merges need $slots slots. Reduce QC_WORKERS." >&2
    exit 2
fi

for index in "${!models[@]}"; do
    model=${models[index]}
    directory=$root/$model
    history=$directory/submitted.jobs
    array=(--job-name="qc-balanced-$model" --cpus-per-task=1 ${dependency[@]+"${dependency[@]}"}
           --time="${QC_WORKER_TIME:-4-00:00:00}" --mem="${QC_WORKER_MEM:-4G}"
           --array="0-$((limits[index] - 1))" "$launcher" worker "$project" "$scheduler" "$directory")
    if [[ $preview == 1 ]]; then
        printf '%q ' sbatch "${options[@]}" "${array[@]}"
        printf '\n'
        job_id=ARRAY_ID
    else
        record_submission "$history" array "${options[@]}" "${array[@]}"
        job_id=$SUBMITTED_JOB_ID
        echo "$model worker array $job_id"
    fi
    # One reader verifies HDF5 blocks while a second CPU compresses the NPZ.
    pack=(--job-name="qc-balanced-pack-$model" --cpus-per-task=2
          --time="${QC_PACK_TIME:-12:00:00}" --mem="${QC_PACK_MEM:-16G}"
          --dependency="afterok:$job_id" --kill-on-invalid-dep=yes
          "$launcher" pack "$project" "$directory" "$root/download")
    if [[ $preview == 1 ]]; then
        printf '%q ' sbatch "${options[@]}" "${pack[@]}"
        printf '\n'
    else
        record_submission "$history" pack "${options[@]}" "${pack[@]}"
        echo "$model pack job $SUBMITTED_JOB_ID after $job_id"
    fi
done
echo "$slots Slurm slots. Tables under $root/download."

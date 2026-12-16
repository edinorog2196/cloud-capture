#!/bin/bash

# Slurm launcher for the 1M-sample O4 (optional ET) cosmological cloud-rate scan.
#
# This runs rate-only cloud detection-rate jobs.  The Python script writes
# rates.npz + metadata.json and intentionally does not write samples.npz, so
# the full scan stays much smaller on disk.

# A readable name shown by squeue and included in the log filename as %x.
#SBATCH --job-name=cloud_rates_cosmo

# Override the one-week default to match the selected cluster partition.
#SBATCH --time=7-00:00:00

# The default wrapper run is 3 BH cases x 64 f values x 64 mu values = 12288
# global tasks.  Override BH_DISTS/TOTAL_TASKS together for a different scan.
#
# Many clusters limit the *maximum array index*, not only the number of array
# elements. Check the per-user array limit too. The default wrapper
# submits 4 chunks as local IDs 0--248, sets TASK_OFFSET to choose the worker
# range, and uses TASK_STRIDE=996. The 996 rate workers plus the prepare and
# pack jobs total 998 submitted jobs while covering all 12288 rate points:
#
#   sbatch --array=0-248%16 --export=ALL,TASK_OFFSET=0,TASK_STRIDE=996   launch_detection_rates.slurm
#   sbatch --array=0-248%16 --export=ALL,TASK_OFFSET=249,TASK_STRIDE=996 launch_detection_rates.slurm
#   ...
#   sbatch --array=0-248%16 --export=ALL,TASK_OFFSET=747,TASK_STRIDE=996 launch_detection_rates.slurm
#
# The array cap is usually overridden by submit_detection_rate_scan.sh.
#SBATCH --array=0-248%16
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
# Rebuilt scans request their larger allocation in the submission wrapper.
#SBATCH --mem=8G
#SBATCH --requeue

# %x=job name, %A=array job ID, %a=array task ID.
#SBATCH --output=logs/%x_%A_%a.log

set -euo pipefail
umask 027

# If your cluster requires a Python module to create/use .venv, load it here.
# module purge
# module load Python/3.11.11

PROJECT="${PROJECT:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}}"
VENV="${VENV:-$PROJECT/.venv}"
PYTHON="${PYTHON:-$VENV/bin/python}"
# Slurm copies this script to its spool, so use the project's helper there.
inputs_script="$PROJECT/cluster/rate_inputs.sh"
if [[ ! -f "$inputs_script" ]]; then inputs_script="$(dirname "${BASH_SOURCE[0]}")/rate_inputs.sh"; fi
source "$inputs_script"
select_rate_inputs
N_SAMPLES="${N_SAMPLES:-1000000}"
N_BATCHES="${N_BATCHES:-20}"
# Mass-segregation strength in p_i = p0 * M_i / M_BH,max.  It is independent
# of the transition-probability threshold below.
P0="${P0:-0.5}"
# Multiplicative variance correction, not the BH spin Xi.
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
if (( N_SAMPLES % 1000000 == 0 )); then
    SAMPLE_TAG="$((N_SAMPLES / 1000000))M"
else
    SAMPLE_TAG="$N_SAMPLES"
fi
OUTPUT_DIR="${OUTPUT_DIR:-$PROJECT/data/output/rates/det_run_${MODEL_TAG}_${SAMPLE_TAG}_O4_Mmax100_beta0p5-1-1p5_p00p5_xi${XI_TAG}_rinfA0p75B1p601_${QC_TAG}_spinuniform_plow0p1}"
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
# SMBH influence radius.  The default evaluates
# log10(r_infl/pc) = A log10(M_SMBH/1e8 Msun) + B and then divides by r_g.
# Set R_MAX_MODEL=m_sigma to recover the historical r_max/r_g=1/sigma^2.
R_MAX_MODEL="${R_MAX_MODEL:-power_law}"
# Keep these fallbacks aligned with R_INFL_A_DEFAULT/R_INFL_B_DEFAULT in fast_rates.py.
R_INFL_A="${R_INFL_A:-0.75}"
R_INFL_B="${R_INFL_B:-1.601}"
# Use semicolons, not commas: Slurm --export uses commas to separate variables.
BH_DISTS="${BH_DISTS:-5:100:0.5;5:100:1;5:100:1.5}"
MTOT_SOURCE_MIN="${MTOT_SOURCE_MIN:-8}"
MTOT_SOURCE_MAX="${MTOT_SOURCE_MAX:-250}"
DL2_MTOT_Z_MAX="${DL2_MTOT_Z_MAX:-400}"
ET_DL2_MTOT_Z_MAX="${ET_DL2_MTOT_Z_MAX:-5250}"
TOTAL_TASKS="${TOTAL_TASKS:-12288}"
TASK_OFFSET="${TASK_OFFSET:-0}"
TASK_STRIDE="${TASK_STRIDE:-0}"
LOCAL_TASK_ID="${SLURM_ARRAY_TASK_ID:-${TASK_ID:-}}"

if [[ "$REQUIRE_P_LOW" != "0" && "$REQUIRE_P_LOW" != "1" ]]; then
    echo "ERROR: REQUIRE_P_LOW must be 0 or 1." >&2
    exit 2
fi

if [[ -z "$LOCAL_TASK_ID" ]]; then
    echo "ERROR: no task ID; submit as a Slurm array or set TASK_ID." >&2
    exit 2
fi
if ! [[ "$TASK_OFFSET" =~ ^[0-9]+$ && "$TASK_STRIDE" =~ ^[0-9]+$ && \
        "$TOTAL_TASKS" =~ ^[1-9][0-9]*$ && "$LOCAL_TASK_ID" =~ ^[0-9]+$ ]]; then
    echo "ERROR: TOTAL_TASKS, TASK_OFFSET, TASK_STRIDE, and task ID must be non-negative integers." >&2
    exit 2
fi
TASK_ID=$((TASK_OFFSET + LOCAL_TASK_ID))
if (( TASK_ID < 0 || TASK_ID >= TOTAL_TASKS )); then
    echo "ERROR: global task ID must lie in [0, $((TOTAL_TASKS - 1))], got $TASK_ID." >&2
    exit 2
fi

build_command() {
    local rate_task_id="$1"
    COMMAND=(
        "$PYTHON" -u "$PROJECT/scripts/run_detection_rate_task.py"
        --task-id "$rate_task_id"
        --project-dir "$PROJECT"
        --results-dir "$RESULTS_DIR"
        --qc-table "$QC_TABLE"
        --output-dir "$OUTPUT_DIR"
        --n-samples "$N_SAMPLES"
        --n-batches "$N_BATCHES"
        --p0 "$P0"
        --xi "$XI"
        --population-model "$POPULATION_MODEL"
        --population-age-gyr "$POPULATION_AGE_GYR"
        --population-k "$POPULATION_K"
        --invalid-cloud-state-policy "$INVALID_CLOUD_STATE_POLICY"
        --cloud-response-q-policy "$CLOUD_RESPONSE_Q_POLICY"
        --probability-threshold "$PROBABILITY_THRESHOLD"
        --spin-distribution "$SPIN_DISTRIBUTION"
        --gaussian-spin-mean "$GAUSSIAN_SPIN_MEAN"
        --gaussian-spin-sigma "$GAUSSIAN_SPIN_SIGMA"
        --bh-age-min-yr "$BH_AGE_MIN_YR"
        --bh-age-max-yr "$BH_AGE_MAX_YR"
        --detector "$DETECTOR"
        --et-detector "$ET_DETECTOR"
        --r-max-model "$R_MAX_MODEL"
        --r-infl-A "$R_INFL_A"
        --r-infl-B "$R_INFL_B"
        --bh-dists "$BH_DISTS"
        --mtot-source-min "$MTOT_SOURCE_MIN"
        --mtot-source-max "$MTOT_SOURCE_MAX"
        --dl2-mtot-z-max "$DL2_MTOT_Z_MAX"
        --et-dl2-mtot-z-max "$ET_DL2_MTOT_Z_MAX"
        --task-stride "$TASK_STRIDE"
        --total-tasks "$TOTAL_TASKS"
    )
    if [[ "$REQUIRE_P_LOW" == "1" ]]; then
        COMMAND+=(--require-p-low)
    else
        COMMAND+=(--no-require-p-low)
    fi
    if [[ -n "${QC_REBUILD_MODEL:-}" ]]; then
        COMMAND+=(--qc-rebuild-model "$QC_REBUILD_MODEL")
    fi
    if [[ -n "${SCAN_PLAN:-}" ]]; then
        COMMAND+=(--scan-plan "$SCAN_PLAN")
    fi
    if [[ "${OVERWRITE_RUNS:-0}" == "1" ]]; then
        COMMAND+=(--overwrite)
    fi
    if [[ "${PREPARE_INPUTS:-0}" == "1" ]]; then
        COMMAND+=(--prepare-inputs)
    fi
}

print_command() {
    printf "command="
    printf " %q" "${COMMAND[@]}"
    printf "\n"
}

if [[ "${DRY_RUN:-0}" == "1" ]]; then
    build_command "$TASK_ID"
    STRIDED_TASK_IDS=()
    DRY_TASK_ID=$TASK_ID
    while (( DRY_TASK_ID < TOTAL_TASKS )); do
        STRIDED_TASK_IDS+=("$DRY_TASK_ID")
        if (( TASK_STRIDE == 0 )); then
            break
        fi
        DRY_TASK_ID=$((DRY_TASK_ID + TASK_STRIDE))
    done
    echo "local_array_task_id=$LOCAL_TASK_ID"
    echo "task_offset=$TASK_OFFSET"
    echo "global_task_id=$TASK_ID"
    echo "task_stride=$TASK_STRIDE"
    echo "total_tasks=$TOTAL_TASKS"
    echo "strided_task_ids=${STRIDED_TASK_IDS[*]}"
    echo "project=$PROJECT"
    echo "results_dir=$RESULTS_DIR"
    echo "output_dir=$OUTPUT_DIR"
    echo "qc_table=$QC_TABLE"
    echo "n_samples=$N_SAMPLES n_batches=$N_BATCHES"
    echo "mass_segregation_p0=$P0 definition=p_i=p0*M_i/MBH_MAX"
    echo "variance_correction_xi=$XI"
    echo "require_p_low=$REQUIRE_P_LOW probability_threshold=$PROBABILITY_THRESHOLD"
    echo "spin_distribution=$SPIN_DISTRIBUTION gaussian_spin_mean=$GAUSSIAN_SPIN_MEAN gaussian_spin_sigma=$GAUSSIAN_SPIN_SIGMA"
    echo "bh_age_distribution=log_uniform bh_age_min_yr=$BH_AGE_MIN_YR bh_age_max_yr=$BH_AGE_MAX_YR"
    echo "detectors=$DETECTOR,$ET_DETECTOR mtot_source_range=$MTOT_SOURCE_MIN:$MTOT_SOURCE_MAX dl2_mtot_z_max=$DL2_MTOT_Z_MAX et_dl2_mtot_z_max=$ET_DL2_MTOT_Z_MAX"
    echo "r_max_model=$R_MAX_MODEL r_infl_A=$R_INFL_A r_infl_B=$R_INFL_B"
    print_command
    exit 0
fi

if [[ -z "${SLURM_CPUS_PER_TASK:-}" ]]; then
    echo "ERROR: SLURM_CPUS_PER_TASK is unset; submit this worker through Slurm." >&2
    exit 2
fi

START_EPOCH=$(date +%s)
on_exit() {
    status=$?
    end_epoch=$(date +%s)
    echo "finished_at=$(date -Is)"
    echo "elapsed_seconds=$((end_epoch - START_EPOCH))"
    echo "exit_status=$status"
}
trap on_exit EXIT

echo "started_at=$(date -Is)"
echo "batch_node=$(hostname -f)"
echo "batch_shell_pid=$$"
echo "slurm_job_id=${SLURM_JOB_ID:-not_set}"
echo "slurm_array_job_id=${SLURM_ARRAY_JOB_ID:-not_set}"
echo "slurm_array_task_id=${SLURM_ARRAY_TASK_ID:-not_set}"
echo "local_array_task_id=$LOCAL_TASK_ID"
echo "global_task_id=$TASK_ID"
echo "task_offset=$TASK_OFFSET"
echo "task_stride=$TASK_STRIDE"
echo "total_tasks=$TOTAL_TASKS"
echo "slurm_job_nodelist=${SLURM_JOB_NODELIST:-not_set}"
echo "slurm_cpus_per_task=${SLURM_CPUS_PER_TASK:-1}"
echo "slurm_memory_per_node_mb=${SLURM_MEM_PER_NODE:-not_set}"
echo "slurm_submit_dir=${SLURM_SUBMIT_DIR:-not_set}"
echo "project=$PROJECT"
echo "results_dir=$RESULTS_DIR"
echo "output_dir=$OUTPUT_DIR"
echo "qc_table=$QC_TABLE"
echo "n_samples=$N_SAMPLES"
echo "n_batches=$N_BATCHES"
echo "require_p_low=$REQUIRE_P_LOW"
echo "probability_threshold=$PROBABILITY_THRESHOLD"
echo "mass_segregation_p0=$P0"
echo "variance_correction_xi=$XI"
echo "spin_distribution=$SPIN_DISTRIBUTION"
echo "gaussian_spin_mean=$GAUSSIAN_SPIN_MEAN"
echo "gaussian_spin_sigma=$GAUSSIAN_SPIN_SIGMA"
echo "bh_age_distribution=log_uniform"
echo "bh_age_min_yr=$BH_AGE_MIN_YR"
echo "bh_age_max_yr=$BH_AGE_MAX_YR"
echo "detector=$DETECTOR"
echo "et_detector=$ET_DETECTOR"
echo "r_max_model=$R_MAX_MODEL"
echo "r_infl_A=$R_INFL_A"
echo "r_infl_B=$R_INFL_B"
echo "bh_dists=$BH_DISTS"
echo "mtot_source_min=$MTOT_SOURCE_MIN"
echo "mtot_source_max=$MTOT_SOURCE_MAX"
echo "dl2_mtot_z_max=$DL2_MTOT_Z_MAX"
echo "et_dl2_mtot_z_max=$ET_DL2_MTOT_Z_MAX"
build_command "$TASK_ID"
print_command

if [[ ! -d "$PROJECT" ]]; then
    echo "ERROR: project directory not found: $PROJECT" >&2
    exit 2
fi
if [[ ! -x "$PYTHON" ]]; then
    echo "ERROR: virtual-environment Python not found: $PYTHON" >&2
    exit 2
fi

cd "$PROJECT"
mkdir -p "$PROJECT/logs" "$OUTPUT_DIR"

export PYTHONPATH="$PROJECT/scripts${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
export MPLBACKEND=Agg

# Numba uses the CPUs allocated to this one Python process.  BLAS libraries
# stay single-threaded to avoid nested oversubscription.
export NUMBA_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

# Some compute nodes need libgcc_s preloaded for Numba/LLVM power lowering.
LIBGCC=""
if command -v gcc >/dev/null 2>&1; then
    candidate=$(gcc -print-file-name=libgcc_s.so.1)
    if [[ -r "$candidate" ]]; then
        LIBGCC="$candidate"
    fi
fi
if [[ -z "$LIBGCC" ]]; then
    for candidate in \
        /lib64/libgcc_s.so.1 \
        /usr/lib64/libgcc_s.so.1 \
        /lib/x86_64-linux-gnu/libgcc_s.so.1; do
        if [[ -r "$candidate" ]]; then
            LIBGCC="$candidate"
            break
        fi
    done
fi
if [[ -z "$LIBGCC" ]]; then
    echo "ERROR: could not locate libgcc_s.so.1 required by Numba/LLVM." >&2
    exit 2
fi
export LD_PRELOAD="$LIBGCC${LD_PRELOAD:+:$LD_PRELOAD}"
echo "libgcc_preload=$LIBGCC"

echo "python_executable=$PYTHON"
"$PYTHON" --version
"$PYTHON" -c '
import os
import sys
import numpy
import scipy
import numba

@numba.njit(fastmath=True)
def fastmath_power_probe(x, n):
    return x ** n

print(f"python_version={sys.version.split()[0]}")
print(f"numpy_version={numpy.__version__}")
print(f"scipy_version={scipy.__version__}")
print(f"numba_version={numba.__version__}")
print(f"numba_threads={numba.get_num_threads()}")
print(f"process_id={os.getpid()}")
print(f"numba_fastmath_power_probe={fastmath_power_probe(2.0, 3)}")
'

build_command "$TASK_ID"
echo "rate_task_start=$TASK_ID"
print_command
srun --ntasks=1 --cpus-per-task="${SLURM_CPUS_PER_TASK:-1}" \
    bash -c '
        echo "worker_node=$(hostname -f)"
        echo "worker_pid=$$"
        echo "worker_started_at=$(date -Is)"
        exec "$@"
    ' bash "${COMMAND[@]}"

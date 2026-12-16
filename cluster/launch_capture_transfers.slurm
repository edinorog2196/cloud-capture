#!/bin/bash

# A readable name shown by squeue and included in the log filename as %x.
#SBATCH --job-name=cloud_transfer

# Ask Slurm to put a preempted job back in the queue. The first clean launch
# overwrites stale data, while a requeued task detects SLURM_RESTART_COUNT and
# resumes its last atomic yp checkpoint. Explicit later continuation runs can
# likewise use CAPTURE_OVERWRITE=0.
#SBATCH --requeue

# One array element uses one node and launches one multithreaded Python process.
#SBATCH --nodes=1
#SBATCH --ntasks=1

# CPU count is supplied by submit_capture_transfers.sh. The authoritative
# combined scan uses eight CPUs per task and at most 28 simultaneous tasks,
# for a maximum allocation of 224 CPUs.

# Memory is allocated per array element. Set PARTITIONS and TIME_LIMIT in
# submit_capture_transfers.sh to values accepted by your cluster.
#SBATCH --mem=8G
#SBATCH --time=7-00:00:00

# Array indices are also supplied by submit_capture_transfers.sh.

# %x=job name, %A=array job ID, %a=array task ID. Standard error goes into the
# same file because no separate --error path is specified.
#SBATCH --output=logs/%x_%A_%a.log

# Send an email when an array task finishes or fails. Depending on the cluster's
# Slurm configuration, END may produce one message for each array element.

# One default array element computes one unique (state, alpha, q) combined
# table containing both channels and all three observables. The probability
# threshold is recorded for downstream use but does not stop this scan; only
# the small-yp |dE_cloud| < |dE_GW| condition terminates a trajectory. Inclinations use
# compute_transfer.py's full default grid, Omega is zero, and omega uses eight
# uniform points in [0, 2*pi). There are 2 states * 2 alphas * 8 q = 32 array
# elements; the submitter caps them at 28 running tasks.
#
# Before submitting, create the log directory:
#   mkdir -p ${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}/logs
#
# Submit the default authoritative combined scan:
#   bash submit_capture_transfers.sh
# This creates one 32-element array with a %28 concurrency cap. The submitter
# exports CAPTURE_OVERWRITE=1 for this clean rerun.
#
# Submit one reduced combined task as a cluster smoke test:
#   sbatch --array=0-0 --cpus-per-task=8 --time=00:15:00 \
#       --export=ALL,CAPTURE_CPUS_PER_TASK=8,CAPTURE_SCAN_MODE=combined \
#       launch_capture_transfers.slurm --smoke-test

set -euo pipefail
umask 027

# If you created .venv after loading a cluster Python module, load the exact
# same module here before using the venv. Discover its name with
# `module avail python` or `module spider Python`, then uncomment/edit:
# module purge
# module load Python/3.11.11

PROJECT="${PROJECT:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}}"
VENV="${VENV:-$PROJECT/.venv}"
PYTHON="${PYTHON:-$VENV/bin/python}"
TASK_ID="${SLURM_ARRAY_TASK_ID:-${TASK_ID:-}}"

# The combined scan is authoritative. CAPTURE_SCAN_MODE=legacy preserves the
# former single-observable/single-channel mapping for targeted old-style runs.
SCAN_MODE="${CAPTURE_SCAN_MODE:-combined}"
case "$SCAN_MODE" in
    combined)
        OBSERVABLE=all
        CHANNELS=(both)
        QS=(0.001 0.01 0.1 0.2 0.3 0.5 0.7 1)
        DEFAULT_RESULTS_DIR="$PROJECT/data/output/transfers"
        DEFAULT_CPUS=8
        DEFAULT_OVERWRITE=1
        ;;
    legacy)
        CHANNELS=(b2b b2f)
        DEFAULT_CPUS=8
        DEFAULT_OVERWRITE=0
        case "${CAPTURE_OBSERVABLE:-energy}" in
            probability|transition_probability|dP|dp)
                OBSERVABLE=dP
                QS=(0.01 0.1 1)
                DEFAULT_RESULTS_DIR="$PROJECT/data/output/probability_scan"
                ;;
            energy|dE|de)
                OBSERVABLE=dE
                QS=(0.001 0.1 0.3 0.5 1)
                DEFAULT_RESULTS_DIR="$PROJECT/data/output/omega_scan"
                ;;
            angular_momentum|dLz|dlz)
                OBSERVABLE=dLz
                QS=(0.001 0.1 0.3 0.5 1)
                DEFAULT_RESULTS_DIR="$PROJECT/data/output/omega_scan"
                ;;
            *)
                echo "ERROR: unsupported CAPTURE_OBSERVABLE=${CAPTURE_OBSERVABLE:-}." >&2
                exit 2
                ;;
        esac
        ;;
    *)
        echo "ERROR: CAPTURE_SCAN_MODE must be combined or legacy, got '$SCAN_MODE'." >&2
        exit 2
        ;;
esac

RESULTS_DIR="${RESULTS_DIR:-$DEFAULT_RESULTS_DIR}"
STATES=(211 322)
ALPHAS_PER_STATE=2
TASK_COUNT=$((${#STATES[@]} * ${#CHANNELS[@]} * ALPHAS_PER_STATE * ${#QS[@]}))

if [[ -z "$TASK_ID" ]]; then
    echo "ERROR: no task ID; submit as a Slurm array or set TASK_ID." >&2
    exit 2
fi
if (( TASK_ID < 0 || TASK_ID >= TASK_COUNT )); then
    echo "ERROR: task ID must lie in [0, $((TASK_COUNT - 1))], got $TASK_ID." >&2
    exit 2
fi

# Decode the array index. q varies fastest, followed by alpha, channel, and
# state. In combined mode CHANNELS contains only "both", giving 32 tasks.

index=$TASK_ID
q_index=$((index % ${#QS[@]}))
index=$((index / ${#QS[@]}))
alpha_index=$((index % 2))
index=$((index / 2))
channel_index=$((index % ${#CHANNELS[@]}))
index=$((index / ${#CHANNELS[@]}))
state_index=$index

STATE="${STATES[$state_index]}"
CHANNEL="${CHANNELS[$channel_index]}"
Q="${QS[$q_index]}"

case "$STATE" in
    211)
        ALPHAS=(0.05 0.1)
        ;;
    322)
        ALPHAS=(0.1 0.2)
        ;;
    *)
        echo "ERROR: unsupported state $STATE." >&2
        exit 2
        ;;
esac
ALPHA="${ALPHAS[$alpha_index]}"

# Enforce the allocation declared by the submitter.
EXPECTED_CPUS="${CAPTURE_CPUS_PER_TASK:-$DEFAULT_CPUS}"
if [[ ! "$EXPECTED_CPUS" =~ ^[1-9][0-9]*$ ]]; then
    echo "ERROR: CAPTURE_CPUS_PER_TASK must be a positive integer." >&2
    exit 2
fi
if [[ -n "${SLURM_CPUS_PER_TASK:-}" ]] && \
   [[ "$SLURM_CPUS_PER_TASK" -ne "$EXPECTED_CPUS" ]]; then
    echo "ERROR: $CHANNEL requires $EXPECTED_CPUS CPUs, but Slurm allocated $SLURM_CPUS_PER_TASK." >&2
    exit 2
fi

# Smoke-test files live below the selected results directory so they can never
# masquerade as production files.
JOB_RESULTS_DIR="$RESULTS_DIR"
if [[ "${1:-}" == "--smoke-test" ]]; then
    JOB_RESULTS_DIR="$RESULTS_DIR/smoke"
fi

# Store the command as a Bash array so every argument remains correctly quoted.
COMMAND=(
    "$PYTHON" -u "$PROJECT/scripts/compute_transfer.py"
    --state "$STATE"
    --observable "$OBSERVABLE"
    --channel "$CHANNEL"
    --alpha "$ALPHA"
    --q "$Q"
    --results-dir "$JOB_RESULTS_DIR"
)
if [[ "$SCAN_MODE" == "combined" ]]; then
    # Inclinations intentionally remain unspecified so compute_transfer.py
    # supplies its complete default grid. Omega is fixed to zero.
    COMMAND+=(
        --ascending 0
        --b2b-lomax 6
        --b2f-lomax 10
        --threshold 0.0001
        --nmax-initial 6
        --max-n-limit 35
        --max-rho-pts 1000
        # Stored as the reference runtime validity threshold. It is not a
        # stopping condition for combined encounter computation.
        --probability-threshold 0.1
        --pericenters
            0
            0.7853981633974483
            1.5707963267948966
            2.356194490192345
            3.141592653589793
            3.9269908169872414
            4.71238898038469
            5.497787143782138
    )
elif [[ "$OBSERVABLE" == "dP" ]]; then
    # This probability scan intentionally has no angular scan.
    COMMAND+=(--inclinations 0 --ascending 0 --pericenter 0)
else
    COMMAND+=(
        --pericenters
            0
            0.7853981633974483
            1.5707963267948966
            2.356194490192345
            3.141592653589793
            3.9269908169872414
            4.71238898038469
            5.497787143782138
    )
fi
OVERWRITE_MODE="${CAPTURE_OVERWRITE:-$DEFAULT_OVERWRITE}"
# A clean submission may intentionally replace old data, but a Slurm requeue
# of that same array element must preserve and resume its atomic checkpoint.
RESTART_COUNT="${SLURM_RESTART_COUNT:-0}"
if [[ "$RESTART_COUNT" =~ ^[0-9]+$ ]] && (( RESTART_COUNT > 0 )); then
    OVERWRITE_MODE=0
fi
case "$OVERWRITE_MODE" in
    0) ;;
    1) COMMAND+=(--overwrite) ;;
    *)
        echo "ERROR: CAPTURE_OVERWRITE must be 0 or 1." >&2
        exit 2
        ;;
esac
if [[ "${1:-}" == "--smoke-test" ]]; then
    COMMAND+=(--smoke-test)
fi

print_command() {
    printf "command="
    printf " %q" "${COMMAND[@]}"
    printf "\n"
}

if [[ "${DRY_RUN:-0}" == "1" ]]; then
    echo "array_task_id=$TASK_ID"
    echo "scan_mode=$SCAN_MODE state=$STATE observable=$OBSERVABLE channel=$CHANNEL alpha=$ALPHA q=$Q"
    echo "required_cpus=$EXPECTED_CPUS"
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
echo "slurm_array_task_id=$TASK_ID"
echo "slurm_job_nodelist=${SLURM_JOB_NODELIST:-not_set}"
echo "slurm_cpus_per_task=${SLURM_CPUS_PER_TASK:-1}"
echo "slurm_memory_per_node_mb=${SLURM_MEM_PER_NODE:-not_set}"
echo "slurm_submit_dir=${SLURM_SUBMIT_DIR:-not_set}"
echo "project=$PROJECT"
echo "results_dir=$JOB_RESULTS_DIR"
echo "slurm_restart_count=$RESTART_COUNT overwrite_mode=$OVERWRITE_MODE"
echo "scan_mode=$SCAN_MODE state=$STATE observable=$OBSERVABLE channel=$CHANNEL alpha=$ALPHA q=$Q"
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
mkdir -p "$JOB_RESULTS_DIR"

export PYTHONPATH="$PROJECT/scripts${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
export MPLBACKEND=Agg

# Numba uses the CPUs allocated to this one Python process. BLAS libraries
# remain single-threaded to avoid nested oversubscription inside Numba work.
export NUMBA_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

# LLVM can lower floating-point powers with integer exponents to __powidf2.
# Some compute-node processes do not load libgcc_s globally, even though the
# same Numba expression works on the login node. Find and preload that runtime
# before any JIT compilation so LLVM can resolve the symbol.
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

# Record the actual interpreter and dependency versions in every task log.
# This also makes the job fail immediately instead of waiting for a numerical
# kernel to reveal a broken or incomplete environment.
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

# The shell below logs the worker process before exec replaces it with Python;
# therefore worker_pid is also the Python process ID.
srun --ntasks=1 --cpus-per-task="${SLURM_CPUS_PER_TASK:-1}" \
    bash -c '
        echo "worker_node=$(hostname -f)"
        echo "worker_pid=$$"
        echo "worker_started_at=$(date -Is)"
        exec "$@"
    ' bash "${COMMAND[@]}"

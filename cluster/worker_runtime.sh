#!/usr/bin/env bash
# Source after the dry-run exit. The worker sets PROJECT and PYTHON.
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

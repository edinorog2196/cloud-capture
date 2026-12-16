#!/bin/bash

# The caller retains the open file descriptor and the lock acquired on its
# open file description. Keep the lock file in place across submissions.
lock_submission() {
    "$PYTHON" -c '
import fcntl
import sys
try:
    fcntl.flock(int(sys.argv[1]), fcntl.LOCK_EX | fcntl.LOCK_NB)
except BlockingIOError:
    sys.exit("Another submission is in progress: " + sys.argv[2])
' "$1" "$2"
}

check_submission_history() {
    local history="$1" active kind previous
    if [[ -s "$history" ]]; then
        if ! command -v squeue >/dev/null; then
            echo "squeue is required to check the recorded jobs in $history." >&2
            return 1
        fi
        active=$(squeue -u "$(id -un)" -h -o '%F') || return
        while read -r kind previous; do
            if [[ ! "$previous" =~ ^[0-9]+$ ]]; then
                echo "Invalid job record in $history: $kind $previous" >&2
                return 1
            fi
            if grep -Eq "^[[:space:]]*${previous}[[:space:]]*$" <<< "$active"; then
                echo "$kind $previous is still active. Check it before restarting." >&2
                return 1
            fi
        done < "$history"
    fi
    if [[ -e "$history.pending" ]]; then
        echo "Unconfirmed Slurm submission in $history.pending. Reconcile with Slurm before restarting." >&2
        return 1
    fi
}

record_submission() {
    local history="$1" kind="$2" result status
    shift 2
    printf '%s\n' "$kind" > "$history.pending"
    if result=$(sbatch "$@"); then
        SUBMITTED_JOB_ID=${result%%;*}
        if [[ ! "$SUBMITTED_JOB_ID" =~ ^[0-9]+$ ]]; then
            echo "Unrecognized sbatch result: $result. See $history.pending." >&2
            return 1
        fi
        printf '%s %s\n' "$kind" "$SUBMITTED_JOB_ID" >> "$history"
        rm -- "$history.pending"
    else
        status=$?
        # A broken connection can leave the result of a submitted RPC unknown.
        echo "sbatch exited with status $status. See $history.pending before retrying." >&2
        return "$status"
    fi
}

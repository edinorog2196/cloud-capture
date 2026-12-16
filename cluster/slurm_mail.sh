#!/bin/bash

# Shared by the submitters only. The private file is data, never shell code.
configure_slurm_mail() {
    local file="$1" recipient="${SBATCH_MAIL_USER:-}" events="${SBATCH_MAIL_TYPE:-}"
    SBATCH_OPTIONS=(--parsable)
    if [[ -z $recipient && -e $file ]]; then
        if [[ ! -f $file || ! -r $file ]]; then
            echo "Cannot read Slurm mail settings from $file" >&2
            return 2
        fi
        recipient=$(<"$file")
        if [[ ! $recipient =~ ^[^@[:space:]]+@[^@[:space:]]+$ ]]; then
            echo "Expected one email address in $file" >&2
            return 2
        fi
    fi
    if [[ -n $recipient ]]; then
        SBATCH_OPTIONS+=(--mail-user="$recipient")
        events=${events:-END,FAIL}
    fi
    if [[ -n $events ]]; then
        SBATCH_OPTIONS+=(--mail-type="$events")
        printf 'Slurm mail: %s (%s)\n' "${recipient:-Slurm default recipient}" "$events"
    else
        echo "Slurm mail disabled. Set SBATCH_MAIL_USER or save your email in $file." >&2
    fi
}

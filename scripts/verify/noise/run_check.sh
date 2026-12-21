#!/bin/bash
#BSUB -J noise_check
#BSUB -q gpu
#BSUB -n 1
#BSUB -gpu "num=1:mode=exclusive_process"
#BSUB -R "span[hosts=1]"
#BSUB -R "rusage[mem=8000]"
#BSUB -W 00:30
#BSUB -o logs/lsf/noise_check_%J.out
#BSUB -e logs/lsf/noise_check_%J.err
#
# Noise extension archive: recompute group means/sds and paired differences
# from the archived CSVs. Python standard library only, no model weights.
#
# Submit from the repository root:
#   bsub < scripts/verify/noise/run_check.sh
#
# Offline preflight without LSF:
#   DRY_RUN=1 bash scripts/verify/noise/run_check.sh
set -uo pipefail

export UV_NO_SYNC=1
export UV_OFFLINE=1
export PYTHONUNBUFFERED=1
export PYTHONDONTWRITEBYTECODE=1
export DRY_RUN="${DRY_RUN:-0}"

repo_root="${LSB_SUBCWD:-$(pwd)}"
cd "$repo_root" || {
    printf 'cannot cd to repository root %s\n' "$repo_root" >&2
    exit 2
}

job_tag="${LSB_JOBNAME:-noise_check}_${LSB_JOBID:-manual_$$}"
job_log_dir="${repo_root}/logs/jobs/${job_tag}"
check_script="experiments/noise/direction/01-noise-direction/results/check.py"
result_dir="experiments/noise/direction/01-noise-direction/results"

if [[ ! -f "$check_script" ]]; then
    printf 'missing required file: %s (cwd=%s)\n' "$check_script" "$(pwd)" >&2
    exit 2
fi
if [[ ! -x .venv/bin/python ]]; then
    printf 'missing .venv/bin/python in %s\n' "$(pwd)" >&2
    exit 2
fi

cmd=(uv run --no-sync python -X utf8 "$check_script")

if [[ "$DRY_RUN" == "1" ]]; then
    printf 'DRY_RUN command:'
    printf ' %q' "${cmd[@]}"
    printf '\nDRY_RUN complete; check was not run\n'
    exit 0
fi

mkdir -p logs/lsf "$job_log_dir"
log_file="${job_log_dir}/check.log"
manifest="${job_log_dir}/manifest.tsv"
start_iso="$(date --iso-8601=seconds)"
start_epoch="$(date +%s)"
host_name="$(hostname)"
visible_gpu="${CUDA_VISIBLE_DEVICES:-none}"

{
    printf 'job_tag=%s\n' "$job_tag"
    printf 'job_id=%s\n' "${LSB_JOBID:-manual}"
    printf 'host=%s\n' "$host_name"
    printf 'cuda_visible_devices=%s\n' "${CUDA_VISIBLE_DEVICES:-<unset>}"
    printf 'git_commit=%s\n' "$(git rev-parse HEAD 2>/dev/null || true)"
    printf 'git_branch=%s\n' "$(git rev-parse --abbrev-ref HEAD 2>/dev/null || true)"
    printf 'command=%s\n' "${cmd[*]}"
} >"${job_log_dir}/job_info.txt"

printf 'job=%s host=%s command=%s\n' "$job_tag" "$host_name" "${cmd[*]}"
"${cmd[@]}" 2>&1 | tee "$log_file"
status=${PIPESTATUS[0]}

end_iso="$(date --iso-8601=seconds)"
end_epoch="$(date +%s)"
wall_seconds=$((end_epoch - start_epoch))
run_status="ok"
if (( status != 0 )); then
    run_status="failed"
fi

printf 'run_id\tmethod\tnoise_type\tsig2\tseed\tstatus\twall_seconds\tstart\tend\thost\tcuda_visible_devices\trun_dir\n' >"$manifest"
printf 'noise_check_D01_summary\tcheck\t-\t-\t-\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
    "$run_status" "$wall_seconds" "$start_iso" "$end_iso" \
    "$host_name" "$visible_gpu" "$result_dir" >>"$manifest"
printf 'end=%s status=%s exit_code=%s wall_seconds=%s\n' \
    "$end_iso" "$run_status" "$status" "$wall_seconds" >>"${job_log_dir}/job_info.txt"
printf 'job %s exiting with status %s\n' "$job_tag" "$status"
exit "$status"

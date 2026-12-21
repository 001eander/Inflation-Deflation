#!/bin/bash
#BSUB -J noise_d05_audit
#BSUB -q gpu
#BSUB -n 1
#BSUB -gpu "num=1:mode=exclusive_process"
#BSUB -R "span[hosts=1]"
#BSUB -R "rusage[mem=16000]"
#BSUB -W 01:00
#BSUB -o logs/lsf/noise_d05_audit_%J.out
#BSUB -e logs/lsf/noise_d05_audit_%J.err
#
# Noise extension archive D05 independent audit, sample mode: 16 representative
# banks (2 per split per reference size: first and last bank), 160,000 queries.
# Recomputes geometry with cKDTree + centered SVD and checks the archived
# results CSV. Does not write records/audit.txt and does not modify archived files.
#
# Submit from the repository root:
#   bsub < scripts/verify/noise/run_d05_audit_sample.sh
#
# Offline preflight without LSF:
#   DRY_RUN=1 bash scripts/verify/noise/run_d05_audit_sample.sh
set -uo pipefail

export UV_NO_SYNC=1
export UV_OFFLINE=1
export PYTHONUNBUFFERED=1
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
export DRY_RUN="${DRY_RUN:-0}"

repo_root="${LSB_SUBCWD:-$(pwd)}"
cd "$repo_root" || {
    printf 'cannot cd to repository root %s\n' "$repo_root" >&2
    exit 2
}

job_tag="${LSB_JOBNAME:-noise_d05_audit}_${LSB_JOBID:-manual_$$}"
job_log_dir="${repo_root}/logs/jobs/${job_tag}"
audit_script="experiments/noise/direction/02-normal-disagreement/records/audit.py"
result_dir="experiments/noise/direction/02-normal-disagreement/results"

if [[ ! -f "$audit_script" ]]; then
    printf 'missing required file: %s (cwd=%s)\n' "$audit_script" "$(pwd)" >&2
    exit 2
fi
if [[ ! -f "${result_dir}/banks.csv" ]]; then
    printf 'missing expected table: %s\n' "${result_dir}/banks.csv" >&2
    exit 2
fi
if [[ ! -x .venv/bin/python ]]; then
    printf 'missing .venv/bin/python in %s\n' "$(pwd)" >&2
    exit 2
fi

# Run from the records directory so the local sampler import is unambiguous.
cmd=(uv run --no-sync python -B -X utf8 "$audit_script" --sample)

if [[ "$DRY_RUN" == "1" ]]; then
    printf 'DRY_RUN command:'
    printf ' %q' "${cmd[@]}"
    printf '\nDRY_RUN complete; D05 sample audit was not run\n'
    exit 0
fi

mkdir -p logs/lsf "$job_log_dir"
log_file="${job_log_dir}/audit_sample.log"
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
    printf 'python_version=%s\n' "$(uv run --no-sync python -V 2>&1)"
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
printf 'noise_d05_audit_sample\tgeometry\t-\t-\t51xxxxx/61xxxxx\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
    "$run_status" "$wall_seconds" "$start_iso" "$end_iso" \
    "$host_name" "$visible_gpu" "$result_dir" >>"$manifest"
printf 'end=%s status=%s exit_code=%s wall_seconds=%s\n' \
    "$end_iso" "$run_status" "$status" "$wall_seconds" >>"${job_log_dir}/job_info.txt"
printf 'job %s exiting with status %s\n' "$job_tag" "$status"
exit "$status"

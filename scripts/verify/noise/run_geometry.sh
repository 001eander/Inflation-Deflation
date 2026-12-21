#!/bin/bash
#BSUB -J noise_geometry
#BSUB -q gpu
#BSUB -n 1
#BSUB -gpu "num=1:mode=exclusive_process"
#BSUB -R "span[hosts=1]"
#BSUB -R "rusage[mem=16000]"
#BSUB -W 01:00
#BSUB -o logs/lsf/noise_geometry_%J.out
#BSUB -e logs/lsf/noise_geometry_%J.err
#
# Noise extension archive D01 local-PCA geometry replay: regenerate the three
# 500-point reference banks and 200,000 shared queries, then check
# k = 8/12/20/adaptive angles against diagnostics/adaptive_k_original.csv.
# No Flow weights are loaded.
#
# Submit from the repository root:
#   bsub < scripts/verify/noise/run_geometry.sh
#
# Offline preflight without LSF:
#   DRY_RUN=1 bash scripts/verify/noise/run_geometry.sh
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

job_tag="${LSB_JOBNAME:-noise_geometry}_${LSB_JOBID:-manual_$$}"
job_log_dir="${repo_root}/logs/jobs/${job_tag}"
geometry_script="experiments/noise/direction/01-noise-direction/diagnostics/geometry.py"
result_dir="experiments/noise/direction/01-noise-direction/diagnostics"

if [[ ! -f "$geometry_script" ]]; then
    printf 'missing required file: %s (cwd=%s)\n' "$geometry_script" "$(pwd)" >&2
    exit 2
fi
if [[ ! -f "${result_dir}/adaptive_k_original.csv" ]]; then
    printf 'missing expected table: %s\n' "${result_dir}/adaptive_k_original.csv" >&2
    exit 2
fi
if [[ ! -x .venv/bin/python ]]; then
    printf 'missing .venv/bin/python in %s\n' "$(pwd)" >&2
    exit 2
fi

cmd=(uv run --no-sync python -X utf8 "$geometry_script")

if [[ "$DRY_RUN" == "1" ]]; then
    printf 'DRY_RUN command:'
    printf ' %q' "${cmd[@]}"
    printf '\nDRY_RUN complete; geometry replay was not run\n'
    exit 0
fi

mkdir -p logs/lsf "$job_log_dir"
log_file="${job_log_dir}/geometry.log"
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
printf 'noise_geometry_D01_replay\tgeometry\t-\t-\t3,4,5\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
    "$run_status" "$wall_seconds" "$start_iso" "$end_iso" \
    "$host_name" "$visible_gpu" "$result_dir" >>"$manifest"
printf 'end=%s status=%s exit_code=%s wall_seconds=%s\n' \
    "$end_iso" "$run_status" "$status" "$wall_seconds" >>"${job_log_dir}/job_info.txt"
printf 'job %s exiting with status %s\n' "$job_tag" "$status"
exit "$status"

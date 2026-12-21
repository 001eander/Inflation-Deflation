#!/bin/bash
#BSUB -J noise_d05_subset
#BSUB -q gpu
#BSUB -n 1
#BSUB -gpu "num=1:mode=exclusive_process"
#BSUB -R "span[hosts=1]"
#BSUB -R "rusage[mem=16000]"
#BSUB -W 01:00
#BSUB -o logs/lsf/noise_d05_subset_%J.out
#BSUB -e logs/lsf/noise_d05_subset_%J.err
#
# Noise extension archive D05 regeneration on a representative subset: 6 banks
# covering all four reference sizes (250/500/1000/2000) and both calibration/test
# splits. Uses the archived run.py evaluate() and compares every field against
# results/banks.csv.
#
# Submit from the repository root:
#   bsub < scripts/verify/noise/run_d05_subset.sh
#
# Offline preflight without LSF:
#   DRY_RUN=1 bash scripts/verify/noise/run_d05_subset.sh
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

job_tag="${LSB_JOBNAME:-noise_d05_subset}_${LSB_JOBID:-manual_$$}"
job_log_dir="${repo_root}/logs/jobs/${job_tag}"
helper="scripts/verify/noise/d05_subset.py"
run_script="experiments/noise/direction/02-normal-disagreement/records/run.py"
out_dir="${repo_root}/outputs/diagnostics/noise_d05_subset"

for required in "$helper" "$run_script" \
    experiments/noise/direction/02-normal-disagreement/results/banks.csv; do
    if [[ ! -f "$required" ]]; then
        printf 'missing required file: %s (cwd=%s)\n' "$required" "$(pwd)" >&2
        exit 2
    fi
done
if [[ ! -x .venv/bin/python ]]; then
    printf 'missing .venv/bin/python in %s\n' "$(pwd)" >&2
    exit 2
fi

cmd=(uv run --no-sync python -B -X utf8 "$helper" --out "$out_dir")

if [[ "$DRY_RUN" == "1" ]]; then
    printf 'DRY_RUN command:'
    printf ' %q' "${cmd[@]}"
    printf '\nDRY_RUN complete; D05 subset was not run\n'
    exit 0
fi

mkdir -p logs/lsf "$job_log_dir" outputs/diagnostics
if [[ -e "$out_dir" ]] && [[ -n "$(ls -A "$out_dir" 2>/dev/null)" ]]; then
    printf 'output directory already exists and is not empty: %s\n' "$out_dir" >&2
    printf 'remove or move it before rerunning to avoid mixing runs\n' >&2
    exit 2
fi
mkdir -p "$out_dir"

log_file="${job_log_dir}/d05_subset.log"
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
printf 'noise_d05_subset\tgeometry\t-\t-\t51xxxxx/61xxxxx\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
    "$run_status" "$wall_seconds" "$start_iso" "$end_iso" \
    "$host_name" "$visible_gpu" "$out_dir" >>"$manifest"
printf 'end=%s status=%s exit_code=%s wall_seconds=%s\n' \
    "$end_iso" "$run_status" "$status" "$wall_seconds" >>"${job_log_dir}/job_info.txt"
printf 'job %s exiting with status %s\n' "$job_tag" "$status"
exit "$status"

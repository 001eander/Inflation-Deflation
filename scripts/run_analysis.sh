#!/bin/bash
#BSUB -J analysis_midpoint
#BSUB -q gpu
#BSUB -n 1
#BSUB -gpu "num=1:mode=exclusive_process"
#BSUB -R "order[ut]"
#BSUB -R "span[hosts=1]"
# torch 2.6.0+cu118 has cubins only up to sm_90 (no sm_89, no PTX), so L20
# nodes gpu14-18 (sm_89) cannot run this env. Also exclude 16G gpu09/gpu10.
#BSUB -R "select[hname!=gpu09&&hname!=gpu10&&hname!=gpu14&&hname!=gpu15&&hname!=gpu16&&hname!=gpu17&&hname!=gpu18]"
#BSUB -R "rusage[mem=16000]"
#BSUB -W 01:00
# LSF on this cluster did not honour -oo/-eo from a submitted script; the
# analysis output is also tee'd to logs/jobs/<job_tag>/analysis.log below.
#BSUB -o logs/lsf/analysis_midpoint_%J.out
#BSUB -e logs/lsf/analysis_midpoint_%J.err
#
# Read-only full-tree analysis: official KS arrays/figures/tables plus the
# 500x500 midpoint re-evaluation of all checkpoints, followed by the Markdown
# reproduction report. Nothing below outputs/sphere_correlated is modified.
#
# Submit from the repository root after user confirmation:
#   bsub < scripts/run_analysis.sh
#
# Offline preflight without LSF:
#   CUDA_VISIBLE_DEVICES=0 LSB_JOBID=manual DRY_RUN=1 bash scripts/run_analysis.sh
set -uo pipefail

export UV_NO_SYNC=1
export UV_OFFLINE=1
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export DRY_RUN="${DRY_RUN:-0}"

repo_root="${LSB_SUBCWD:-$(pwd)}"
cd "$repo_root" || {
    printf 'cannot cd to repository root %s\n' "$repo_root" >&2
    exit 2
}
export REPO_ROOT="$repo_root"

job_tag="${LSB_JOBNAME:-analysis_midpoint}_${LSB_JOBID:-manual_$$}"
job_log_dir="${repo_root}/logs/jobs/${job_tag}"
export JOB_TAG="$job_tag"
export JOB_LOG_DIR="$job_log_dir"

mkdir -p logs/lsf "$job_log_dir" outputs/analysis

info_file="${job_log_dir}/job_info.txt"
log_file="${job_log_dir}/analysis.log"
{
    printf 'job_tag=%s\n' "$job_tag"
    printf 'job_id=%s\n' "${LSB_JOBID:-manual}"
    printf 'host=%s\n' "$(hostname)"
    printf 'start=%s\n' "$(date --iso-8601=seconds)"
    printf 'command=uv run --no-sync python scripts/analyze_results.py --midpoint --device cuda:0\n'
    printf 'cuda_visible_devices=%s\n' "${CUDA_VISIBLE_DEVICES:-<unset>}"
    printf 'git_commit=%s\n' "$(git rev-parse HEAD 2>/dev/null || true)"
    printf 'git_branch=%s\n' "$(git rev-parse --abbrev-ref HEAD 2>/dev/null || true)"
    printf 'git_dirty=%s\n' "$(git status --porcelain 2>/dev/null | wc -l)"
} >"$info_file"

printf 'job=%s host=%s cwd=%s job_log_dir=%s\n' \
    "$job_tag" "$(hostname)" "$(pwd)" "$job_log_dir"
if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader || true
fi

if [[ "$DRY_RUN" == "1" ]]; then
    printf 'DRY_RUN: uv run --no-sync python scripts/analyze_results.py --midpoint --device cuda:0\n'
    printf 'DRY_RUN complete; analysis was not run\n'
    exit 0
fi

uv run --no-sync python scripts/analyze_results.py --midpoint --device cuda:0 \
    >>"$log_file" 2>&1
status=$?

if (( status == 0 )); then
    uv run --no-sync python scripts/write_report.py >>"$log_file" 2>&1
    status=$?
fi

{
    printf 'end=%s\n' "$(date --iso-8601=seconds)"
    printf 'status=%s\n' "$status"
} >>"$info_file"

printf 'job %s exiting with status %s\n' "$job_tag" "$status"
exit "$status"

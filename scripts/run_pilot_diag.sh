#!/bin/bash
#BSUB -J pilot_diag
#BSUB -q gpu
#BSUB -n 4
#BSUB -gpu "num=4:mode=exclusive_process"
#BSUB -R "order[ut]"
#BSUB -R "span[hosts=1]"
# torch 2.6.0+cu118 ships cubins only up to sm_90 (no sm_89, no PTX), so L20
# nodes gpu14-18 (sm_89) cannot run this env. Also exclude 16G gpu09/gpu10.
#BSUB -R "select[hname!=gpu09&&hname!=gpu10&&hname!=gpu14&&hname!=gpu15&&hname!=gpu16&&hname!=gpu17&&hname!=gpu18]"
#BSUB -R "rusage[mem=16000]"
#BSUB -W 01:00
#BSUB -oo logs/lsf/pilot_diag_%J.out
#BSUB -eo logs/lsf/pilot_diag_%J.err
#
# Diagnostic follow-up to pilot 451357: four extra NID runs (seed variance and
# nearby sigma), then a read-only best-vs-final checkpoint evaluation of the
# existing NID@1e-3 seed2 run. Outputs go to outputs/diagnostics/ so they do not
# contaminate the main single-seed result tree.
#
# Submit from the repository root after user confirmation:
#   bsub < scripts/run_pilot_diag.sh
#
# Offline preflight without LSF:
#   CUDA_VISIBLE_DEVICES=0,1,2,3 LSB_JOBID=local DRY_RUN=1 \
#       bash scripts/run_pilot_diag.sh
set -uo pipefail

export UV_NO_SYNC=1
export UV_OFFLINE=1
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export DRY_RUN="${DRY_RUN:-0}"
export FORCE_RERUN="${FORCE_RERUN:-0}"

repo_root="${LSB_SUBCWD:-$(pwd)}"
cd "$repo_root" || {
    printf 'cannot cd to repository root %s\n' "$repo_root" >&2
    exit 2
}
export REPO_ROOT="$repo_root"

job_tag="${LSB_JOBNAME:-pilot_diag}_${LSB_JOBID:-manual_$$}"
job_log_dir="${repo_root}/logs/jobs/${job_tag}"
export JOB_TAG="$job_tag"
export JOB_LOG_DIR="$job_log_dir"
run_list="${repo_root}/scripts/runs/pilot_diag.tsv"
export OUTPUT_ROOT="${OUTPUT_ROOT:-${repo_root}/outputs/diagnostics/pilot_nid_spread}"

for required in main_cluster.py "$run_list" scripts/run_worker.sh scripts/eval_checkpoints.py; do
    if [[ ! -f "$required" ]]; then
        printf 'missing required file: %s (cwd=%s)\n' "$required" "$(pwd)" >&2
        exit 2
    fi
done

mkdir -p logs/lsf "$job_log_dir" outputs/diagnostics/pilot_nid_spread

printf 'job=%s host=%s cwd=%s job_log_dir=%s dry_run=%s force_rerun=%s\n' \
    "$job_tag" "$(hostname)" "$(pwd)" "$job_log_dir" "$DRY_RUN" "$FORCE_RERUN"
printf 'CUDA_VISIBLE_DEVICES=%s\n' "${CUDA_VISIBLE_DEVICES:-<unset>}"
if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader || true
fi

if [[ -z "${CUDA_VISIBLE_DEVICES:-}" ]]; then
    printf 'LSF did not export CUDA_VISIBLE_DEVICES; refusing to guess GPU ids\n' >&2
    exit 2
fi

IFS=',' read -r -a gpus <<<"$CUDA_VISIBLE_DEVICES"
if (( ${#gpus[@]} != 4 )); then
    printf 'expected 4 allocated GPUs, got %s: %s\n' \
        "${#gpus[@]}" "$CUDA_VISIBLE_DEVICES" >&2
    exit 2
fi
printf 'physical GPUs: %s\n' "${gpus[*]}"
unset CUDA_VISIBLE_DEVICES

pids=()
trap 'kill "${pids[@]}" 2>/dev/null || true' TERM INT

for i in "${!gpus[@]}"; do
    worker_log="${job_log_dir}/w${i}.log"
    status_tsv="${job_log_dir}/w${i}.tsv"
    printf 'launch worker %s on physical GPU %s\n' "$i" "${gpus[$i]}"
    CUDA_VISIBLE_DEVICES="${gpus[$i]}" \
        bash "${repo_root}/scripts/run_worker.sh" \
        "$i" "${#gpus[@]}" "$run_list" "$worker_log" "$status_tsv" &
    pids+=("$!")
done

status=0
for pid in "${pids[@]}"; do
    wait "$pid"
    code=$?
    if (( code > status )); then
        status=$code
    fi
done
trap - TERM INT

manifest="${job_log_dir}/manifest.tsv"
first_tsv="${job_log_dir}/w0.tsv"
if [[ -f "$first_tsv" ]]; then
    {
        head -n 1 "$first_tsv"
        for f in "${job_log_dir}"/w*.tsv; do
            [[ -f "$f" ]] && tail -n +2 "$f"
        done
    } >"$manifest"
    printf 'manifest: %s\n' "$manifest"
fi

eval_cmd=(
    uv run --no-sync python "${repo_root}/scripts/eval_checkpoints.py"
    --run-dir "${repo_root}/outputs/sphere_correlated/sphere/correlated/normal/sig2_0.001_seed_2"
    --output-dir "${repo_root}/outputs/diagnostics/checkpoint_eval/nid_sig2_0.001_seed_2"
    --noise-type normal
    --sig2 0.001
    --seed 2
    --cuda 0
)

if [[ "$DRY_RUN" == "1" ]]; then
    printf 'DRY_RUN checkpoint eval: CUDA_VISIBLE_DEVICES=%s ' "${gpus[0]}"
    printf '%q ' "${eval_cmd[@]}"
    printf '\nDRY_RUN complete; no training or evaluation was run\n'
    exit "$status"
fi

printf 'running checkpoint eval on physical GPU %s\n' "${gpus[0]}"
CUDA_VISIBLE_DEVICES="${gpus[0]}" "${eval_cmd[@]}"
eval_status=$?
if (( eval_status > status )); then
    status=$eval_status
fi

printf 'job %s exiting with status %s\n' "$job_tag" "$status"
exit "$status"

#!/bin/bash
#BSUB -J cifar10_full
#BSUB -q gpu
#BSUB -n 1
#BSUB -gpu "num=1:mode=exclusive_process"
# torch 2.6.0+cu118 ships cubins up to sm_90 (no sm_89/sm_89 PTX), so L20
# nodes gpu14-gpu18 cannot run this env. Also exclude 16G gpu09/gpu10.
#BSUB -R "select[hname!=gpu09&&hname!=gpu10&&hname!=gpu14&&hname!=gpu15&&hname!=gpu16&&hname!=gpu17&&hname!=gpu18]"
#BSUB -R "rusage[mem=48000]"
#BSUB -W 24:00
#BSUB -oo logs/lsf/cifar10_full_%J.out
#BSUB -eo logs/lsf/cifar10_full_%J.err
#
# Submit from the repository root after confirmation:
#   bsub < scripts/image_generation/run_cifar10_full.sh
#
# The script only reports its own failure status; it never cancels or
# resubmits other jobs automatically.
#
# Offline dry-run (prints commands, trains nothing):
#   OUTPUT_ROOT=/tmp/out ANALYSIS_ROOT=/tmp/analysis LOGS_ROOT=/tmp/logs \
#       bash scripts/image_generation/run_cifar10_full.sh --dry-run
#
# Shard the (D, seed) matrix across independent jobs:
#   WORKER_INDEX=0 WORKER_COUNT=3 bsub < scripts/image_generation/run_cifar10_full.sh
#   WORKER_INDEX=1 WORKER_COUNT=3 bsub < scripts/image_generation/run_cifar10_full.sh
#   WORKER_INDEX=2 WORKER_COUNT=3 bsub < scripts/image_generation/run_cifar10_full.sh
set -uo pipefail

export UV_NO_SYNC=1
export UV_OFFLINE=1
export PYTHONUNBUFFERED=1

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_root="${REPO_ROOT:-$(cd "${SCRIPT_DIR}/../.." && pwd)}"
if [[ -n "${LSB_SUBCWD:-}" && -z "${REPO_ROOT:-}" && -f "${LSB_SUBCWD}/image_generation/__init__.py" ]]; then
    repo_root="${LSB_SUBCWD}"
fi
cd "$repo_root" || {
    printf 'cannot cd to repository root %s\n' "$repo_root" >&2
    exit 2
}

output_root="${OUTPUT_ROOT:-${repo_root}/outputs/diagnostics/image_generation}"
analysis_root="${ANALYSIS_ROOT:-${repo_root}/outputs/analysis/image_generation}"
logs_root="${LOGS_ROOT:-${repo_root}/logs/jobs}"
job_tag="${LSB_JOBNAME:-cifar10_full}_${LSB_JOBID:-local_$$}"
worker_index="${WORKER_INDEX:-0}"
worker_count="${WORKER_COUNT:-${NUM_WORKERS:-1}}"
device="${DEVICE:-auto}"
dry_run="${DRY_RUN:-0}"
reuse_flag="--skip-existing"
if [[ "${FORCE_RERUN:-0}" == "1" ]]; then
    reuse_flag="--force"
fi

usage() {
    cat <<'USAGE'
Usage: run_cifar10_full.sh [--dry-run] [--worker-index N] [--worker-count N]
                           [extra image_generation run args...]
Environment: OUTPUT_ROOT, ANALYSIS_ROOT, LOGS_ROOT, DRY_RUN, WORKER_INDEX,
WORKER_COUNT, FORCE_RERUN, DEVICE, VARIANCES, N_SAMPLES, DIMS, SEEDS,
MATCH_MODES, ALPHAS, EVALUATE_TEST, INCEPTION_WEIGHTS, PYTHON_BIN.
USAGE
}

forward_args=()
while (( $# > 0 )); do
    case "$1" in
        --dry-run)
            dry_run=1
            shift
            ;;
        --worker-index)
            worker_index="${2:-}"
            shift 2 || { usage >&2; exit 2; }
            ;;
        --worker-index=*)
            worker_index="${1#*=}"
            shift
            ;;
        --worker-count|--num-workers)
            worker_count="${2:-}"
            shift 2 || { usage >&2; exit 2; }
            ;;
        --worker-count=*|--num-workers=*)
            worker_count="${1#*=}"
            shift
            ;;
        --skip-existing)
            reuse_flag="--skip-existing"
            shift
            ;;
        --force)
            reuse_flag="--force"
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            forward_args+=("$1")
            shift
            ;;
    esac
done
if ! [[ "$worker_index" =~ ^[0-9]+$ && "$worker_count" =~ ^[0-9]+$ ]] || (( worker_count < 1 || worker_index >= worker_count )); then
    printf 'invalid worker sharding: index=%s count=%s\n' "$worker_index" "$worker_count" >&2
    exit 2
fi

py_cmd=()
if [[ -n "${PYTHON_BIN:-}" ]]; then
    py_cmd=("${PYTHON_BIN}")
elif [[ -x "${repo_root}/.venv/bin/python" ]]; then
    py_cmd=("${repo_root}/.venv/bin/python")
elif command -v uv >/dev/null 2>&1; then
    py_cmd=(uv run --no-sync python)
else
    printf 'no python interpreter found (set PYTHON_BIN, create .venv or install uv)\n' >&2
    exit 2
fi

cli_args=(
    -B -u -m image_generation run
    --preset cifar10-full
    --dataset cifar10
    --output-root "$output_root"
    --logs-root "$logs_root"
    --analysis-root "$analysis_root"
    --job-tag "$job_tag"
    --device "$device"
    --worker-index "$worker_index"
    --num-workers "$worker_count"
    "$reuse_flag"
)
if [[ -n "${VARIANCES:-}" ]]; then cli_args+=(--variances "$VARIANCES"); fi
if [[ -n "${N_SAMPLES:-}" ]]; then cli_args+=(--n-samples "$N_SAMPLES"); fi
if [[ -n "${DIMS:-}" ]]; then cli_args+=(--dims "$DIMS"); fi
if [[ -n "${SEEDS:-}" ]]; then cli_args+=(--seeds "$SEEDS"); fi
if [[ -n "${MATCH_MODES:-}" ]]; then cli_args+=(--match-modes "$MATCH_MODES"); fi
if [[ -n "${ALPHAS:-}" ]]; then cli_args+=(--alphas "$ALPHAS"); fi
if [[ -n "${INCEPTION_WEIGHTS:-}" ]]; then cli_args+=(--inception-weights "$INCEPTION_WEIGHTS"); fi
if [[ "${EVALUATE_TEST:-0}" == "1" ]]; then cli_args+=(--evaluate-test); fi
cli_args+=("${forward_args[@]}")

if [[ "$dry_run" == "1" ]]; then
    printf 'job=%s host=%s cwd=%s worker=%s/%s dry_run=1\n' \
        "$job_tag" "$(hostname)" "$(pwd)" "$worker_index" "$worker_count"
    printf 'dry_run command:'
    for arg in "${py_cmd[@]}" "${cli_args[@]}"; do
        if [[ "$arg" =~ ^[A-Za-z0-9_./:=,+-]+$ ]]; then
            printf ' %s' "$arg"
        else
            printf ' %q' "$arg"
        fi
    done
    printf '\n'
    printf 'dry_run complete; no training was run\n'
    exit 0
fi

job_log_dir="${logs_root}/${job_tag}"
worker_log="${job_log_dir}/w${worker_index}_cifar10_full.log"
mkdir -p "${repo_root}/logs/lsf" "$job_log_dir" "$output_root" "$analysis_root"

printf 'job=%s host=%s cwd=%s worker=%s/%s output_root=%s analysis_root=%s\n' \
    "$job_tag" "$(hostname)" "$(pwd)" "$worker_index" "$worker_count" "$output_root" "$analysis_root"
if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader || true
fi

"${py_cmd[@]}" "${cli_args[@]}" >"$worker_log" 2>&1
run_code=$?
printf 'cifar10_full run exit=%s worker_log=%s\n' "$run_code" "$worker_log"
status=$run_code

if (( status == 0 && worker_count == 1 && ${RUN_CHECK:-1} == 1 )); then
    check_log="${job_log_dir}/w${worker_index}_check.log"
    check_report="${job_log_dir}/check_report.json"
    "${py_cmd[@]}" -B -u -m image_generation check \
        --preset cifar10-full --output-root "$output_root" \
        --report-path "$check_report" >"$check_log" 2>&1
    check_code=$?
    cat "$check_log"
    printf 'cifar10_full check exit=%s check_log=%s report=%s\n' \
        "$check_code" "$check_log" "$check_report"
    if (( check_code > status )); then status=$check_code; fi
elif (( status == 0 && worker_count > 1 )); then
    printf 'sharded run: run "image_generation check --preset cifar10-full" after all workers finish\n'
fi

printf 'job %s finished status=%s\n' "$job_tag" "$status"
exit "$status"

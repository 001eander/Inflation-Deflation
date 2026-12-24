# Shared Bash runner sourced by run_mnist_full.sh and run_cifar10_full.sh.
# It keeps dry-run, worker sharding, skip-existing/force, worker logging and
# post-run audit behavior identical across the full-matrix LSF scripts.
#
# Usage from a preset script:
#   run_full_experiment <preset> <dataset> <default_job_name> <usage_env> "$@"

run_full_experiment() {
    local preset="$1"
    local dataset="$2"
    local default_job_name="$3"
    local usage_env="$4"
    shift 4

    export UV_NO_SYNC=1
    export UV_OFFLINE=1
    export PYTHONUNBUFFERED=1

    local script_dir
    script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
    local repo_root="${REPO_ROOT:-$(cd "${script_dir}/../.." && pwd)}"
    if [[ -n "${LSB_SUBCWD:-}" && -z "${REPO_ROOT:-}" && -f "${LSB_SUBCWD}/image_generation/__init__.py" ]]; then
        repo_root="${LSB_SUBCWD}"
    fi
    cd "$repo_root" || {
        printf 'cannot cd to repository root %s\n' "$repo_root" >&2
        exit 2
    }

    local output_root="${OUTPUT_ROOT:-${repo_root}/outputs/diagnostics/image_generation}"
    local analysis_root="${ANALYSIS_ROOT:-${repo_root}/outputs/analysis/image_generation}"
    local logs_root="${LOGS_ROOT:-${repo_root}/logs/jobs}"
    local job_tag="${LSB_JOBNAME:-${default_job_name}}_${LSB_JOBID:-local_$$}"
    local worker_index="${WORKER_INDEX:-0}"
    local worker_count="${WORKER_COUNT:-${NUM_WORKERS:-1}}"
    local device="${DEVICE:-auto}"
    local dry_run="${DRY_RUN:-0}"
    local reuse_flag="--skip-existing"
    if [[ "${FORCE_RERUN:-0}" == "1" ]]; then
        reuse_flag="--force"
    fi

    usage() {
        cat <<USAGE
Usage: run_${default_job_name}.sh [--dry-run] [--worker-index N] [--worker-count N]
                         [extra image_generation run args...]
Environment: OUTPUT_ROOT, ANALYSIS_ROOT, LOGS_ROOT, DRY_RUN, WORKER_INDEX,
WORKER_COUNT, FORCE_RERUN, DEVICE, ${usage_env}, PYTHON_BIN.
USAGE
    }

    local forward_args=()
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

    local py_cmd=()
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

    local cli_args=(
        -B -u -m image_generation run
        --preset "$preset"
        --dataset "$dataset"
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
    if [[ "$dataset" == "cifar10" && -n "${INCEPTION_WEIGHTS:-}" ]]; then
        cli_args+=(--inception-weights "$INCEPTION_WEIGHTS")
    fi
    if [[ "${EVALUATE_TEST:-0}" == "1" ]]; then cli_args+=(--evaluate-test); fi
    cli_args+=("${forward_args[@]}")

    if [[ "$dry_run" == "1" ]]; then
        printf 'job=%s host=%s cwd=%s worker=%s/%s dry_run=1\n' \
            "$job_tag" "$(hostname)" "$(pwd)" "$worker_index" "$worker_count"
        printf 'dry_run command:'
        local arg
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

    local job_log_dir="${logs_root}/${job_tag}"
    local worker_log="${job_log_dir}/w${worker_index}.log"
    mkdir -p "${repo_root}/logs/lsf" "$job_log_dir" "$output_root" "$analysis_root"

    printf 'job=%s host=%s cwd=%s worker=%s/%s output_root=%s analysis_root=%s\n' \
        "$job_tag" "$(hostname)" "$(pwd)" "$worker_index" "$worker_count" "$output_root" "$analysis_root"
    if command -v nvidia-smi >/dev/null 2>&1; then
        nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader || true
    fi

    "${py_cmd[@]}" "${cli_args[@]}" >"$worker_log" 2>&1
    local run_code=$?
    printf '%s run exit=%s worker_log=%s\n' "$preset" "$run_code" "$worker_log"
    local status=$run_code

    if (( status == 0 && worker_count == 1 && ${RUN_CHECK:-1} == 1 )); then
        local check_log="${job_log_dir}/w${worker_index}_check.log"
        local check_report="${job_log_dir}/w${worker_index}_check.json"
        "${py_cmd[@]}" -B -u -m image_generation check \
            --preset "$preset" --output-root "$output_root" \
            --report-path "$check_report" >"$check_log" 2>&1
        local check_code=$?
        cat "$check_log"
        printf '%s check exit=%s check_log=%s report=%s\n' \
            "$preset" "$check_code" "$check_log" "$check_report"
        if (( check_code > status )); then status=$check_code; fi
    elif (( status == 0 && worker_count > 1 )); then
        printf 'sharded run: run "image_generation check --preset %s" after all workers finish\n' "$preset"
    fi

    printf 'job %s finished status=%s\n' "$job_tag" "$status"
    exit "$status"
}

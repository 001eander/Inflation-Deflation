#!/bin/bash
# Serial worker for one GPU inside an LSF multi-GPU job.
#
# Usage:
#   run_worker.sh <worker_index> <num_workers> <run_list> <worker_log> <status_tsv>
#
# Rows of <run_list> are assigned round-robin by worker_index. The worker runs
# each assigned run serially, writes one log per run, appends a status row to
# <status_tsv>, and writes <run_dir>/walltime.txt for audit.
#
# Environment:
#   REPO_ROOT      repository root (default: parent of this script)
#   OUTPUT_ROOT    results root (default: outputs/sphere_correlated)
#   JOB_TAG        log tag, usually pilot_anchor_<LSB_JOBID> (default: manual_<pid>)
#   JOB_LOG_DIR    per-job log directory (default: logs/jobs/<JOB_TAG>)
#   DRY_RUN=1      resolve runs and print commands without executing anything
#   FORCE_RERUN=1  rerun even when all four official artifacts already exist
set -uo pipefail

# Keep the worker offline even when invoked outside the LSF job wrapper.
export UV_NO_SYNC=1
export UV_OFFLINE=1
export PYTHONUNBUFFERED=1

usage() {
    cat <<'EOF'
Usage: run_worker.sh <worker_index> <num_workers> <run_list> <worker_log> <status_tsv>
EOF
}

if (( $# != 5 )); then
    usage >&2
    exit 2
fi

worker_index=$1
num_workers=$2
run_list=$3
worker_log=$4
status_tsv=$5

if [[ ! -f "$run_list" ]]; then
    echo "run list not found: $run_list" >&2
    exit 2
fi
if ! [[ "$worker_index" =~ ^[0-9]+$ ]] || ! [[ "$num_workers" =~ ^[0-9]+$ ]]; then
    echo "worker_index and num_workers must be non-negative integers" >&2
    exit 2
fi
if (( num_workers < 1 || worker_index >= num_workers )); then
    echo "invalid worker_index=${worker_index} num_workers=${num_workers}" >&2
    exit 2
fi

script_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
repo_root=${REPO_ROOT:-$(cd "${script_dir}/.." && pwd)}
output_root=${OUTPUT_ROOT:-outputs/sphere_correlated}
job_tag=${JOB_TAG:-manual_$$}
job_log_dir=${JOB_LOG_DIR:-${repo_root}/logs/jobs/${job_tag}}
dry_run=${DRY_RUN:-0}
force_rerun=${FORCE_RERUN:-0}

cd "$repo_root" || exit 2
mkdir -p "$(dirname "$worker_log")" "$(dirname "$status_tsv")" \
    "$output_root" "$job_log_dir"
host_name=$(hostname)

# Send worker-level progress to its log; per-run training output goes to the
# per-run log file below.
exec >>"$worker_log" 2>&1

printf 'worker=%s/%s job_tag=%s host=%s cuda_visible_devices=%s\n' \
    "$worker_index" "$num_workers" "$job_tag" "$host_name" \
    "${CUDA_VISIBLE_DEVICES:-<unset>}"
printf 'repo_root=%s output_root=%s run_list=%s job_log_dir=%s dry_run=%s force_rerun=%s\n' \
    "$repo_root" "$output_root" "$run_list" "$job_log_dir" "$dry_run" "$force_rerun"

preflight_cuda() {
    uv run --no-sync python - <<'PY'
import sys

import torch

if not torch.cuda.is_available():
    sys.exit("torch.cuda.is_available() is False")

name = torch.cuda.get_device_name(0)
major, minor = torch.cuda.get_device_capability(0)
# Force one kernel launch: a cubin/PTX arch mismatch fails here, not mid-training.
value = (torch.ones(1, device="cuda") + 1.0).item()
torch.cuda.synchronize()
print(f"cuda ok: {name} sm_{major}{minor} probe={value}")
PY
}

if [[ "$dry_run" != "1" ]]; then
    preflight_log="${job_log_dir}/w${worker_index}_preflight.log"
    if preflight_cuda >"$preflight_log" 2>&1; then
        printf 'CUDA preflight: %s\n' "$(cat "$preflight_log")"
    else
        printf 'CUDA preflight FAILED on GPU %s:\n' \
            "${CUDA_VISIBLE_DEVICES:-<unset>}"
        cat "$preflight_log"
        printf 'worker=%s/%s done preflight_failed\n' \
            "$worker_index" "$num_workers"
        exit 1
    fi
fi

printf 'run_id\tmethod\tnoise_type\tsig2\tseed\tstatus\twall_seconds\tstart\tend\thost\tcuda_visible_devices\trun_dir\n' \
    >"$status_tsv"

artifacts=(config.txt checkpoint_best.pt KS_final.npy density_flow.npy)

run_slot=0
assigned=0
worker_status=0

while IFS=$'\t' read -r run_id method dataset latent noise_type sig2 seed array_index entrypoint; do
    case "$run_id" in
        ''|'#'*) continue ;;
    esac

    slot=$run_slot
    run_slot=$((run_slot + 1))
    if (( slot % num_workers != worker_index )); then
        continue
    fi
    assigned=$((assigned + 1))

    if [[ -z "$run_id" || -z "$method" || -z "$dataset" || -z "$latent" || \
          -z "$noise_type" || -z "$sig2" || -z "$seed" || -z "$entrypoint" ]]; then
        printf 'malformed run list row %s: method=%s entrypoint=%s\n' \
            "$run_id" "$method" "$entrypoint"
        worker_status=1
        continue
    fi

    case "$method" in
        nid|iid)
            if [[ ! "$array_index" =~ ^[0-9]+$ ]]; then
                printf 'run %s: method=%s needs a numeric array_index, got %s\n' \
                    "$run_id" "$method" "$array_index"
                worker_status=1
                continue
            fi
            ;;
        fom)
            array_index=-
            ;;
        *)
            printf 'run %s: unknown method %s\n' "$run_id" "$method"
            worker_status=1
            continue
            ;;
    esac

    run_dir="${output_root}/${dataset}/${latent}/${noise_type}/sig2_${sig2}_seed_${seed}"

    complete=1
    for artifact in "${artifacts[@]}"; do
        if [[ ! -s "${run_dir}/${artifact}" ]]; then
            complete=0
            break
        fi
    done
    if (( complete )) && [[ "$force_rerun" != "1" ]]; then
        printf 'skip %s: all official artifacts already exist in %s\n' \
            "$run_id" "$run_dir"
        printf '%s\t%s\t%s\t%s\t%s\tskipped\t0\t\t\t%s\t%s\t%s\n' \
            "$run_id" "$method" "$noise_type" "$sig2" "$seed" \
            "$host_name" "${CUDA_VISIBLE_DEVICES:-<unset>}" "$run_dir" >>"$status_tsv"
        continue
    fi

    cmd=(
        uv run --no-sync python "$entrypoint"
        --output_dir "$output_root"
        --dataset "$dataset"
        --latent_distribution "$latent"
        --noise_type "$noise_type"
        --data_dim 3
        --hidden_dim 210
        --n_hidden 6
        --lr 0.1
        --lr_decay 0.5
        --lr_patience 2000
        --n_gradient_steps 50000
        --batch_size 200
        --seed "$seed"
        --cuda 0
        --train
        --calculate_KS
    )
    if [[ "$method" == "fom" ]]; then
        cmd+=(--sig2 "$sig2")
    fi

    run_log="${job_log_dir}/w${worker_index}_${run_id}.log"
    start_iso=$(date '+%Y-%m-%dT%H:%M:%S%z')
    start_epoch=$(date +%s)
    wall_seconds=0
    status=ok

    if [[ "$dry_run" == "1" ]]; then
        printf 'DRY_RUN run %s: SLURM_ARRAY_TASK_ID=%s CUDA_VISIBLE_DEVICES=%s ' \
            "$run_id" "$array_index" "${CUDA_VISIBLE_DEVICES:-<unset>}"
        printf '%q ' "${cmd[@]}"
        printf '\n'
        status=dry-run
    else
        mkdir -p "$run_dir"
        printf 'start %s at %s; log=%s\n' "$run_id" "$start_iso" "$run_log"
        if [[ "$method" == "fom" ]]; then
            "${cmd[@]}" >"$run_log" 2>&1
        else
            SLURM_ARRAY_TASK_ID="$array_index" "${cmd[@]}" >"$run_log" 2>&1
        fi
        code=$?
        end_epoch=$(date +%s)
        wall_seconds=$((end_epoch - start_epoch))

        if (( code != 0 )); then
            status=failed
            worker_status=1
        else
            for artifact in "${artifacts[@]}"; do
                if [[ ! -s "${run_dir}/${artifact}" ]]; then
                    printf 'run %s exited 0 but is missing %s\n' "$run_id" "$artifact"
                    status=incomplete
                    worker_status=1
                    break
                fi
            done
        fi

        {
            printf 'run_id=%s\n' "$run_id"
            printf 'method=%s\n' "$method"
            printf 'output_dir=%s\n' "$run_dir"
            printf 'status=%s\n' "$status"
            printf 'exit_code=%s\n' "$code"
            printf 'wall_seconds=%s\n' "$wall_seconds"
            printf 'start=%s\n' "$start_iso"
            printf 'end=%s\n' "$(date '+%Y-%m-%dT%H:%M:%S%z')"
            printf 'host=%s\n' "$host_name"
            printf 'cuda_visible_devices=%s\n' "${CUDA_VISIBLE_DEVICES:-<unset>}"
            printf 'slurm_array_task_id=%s\n' "$array_index"
        } >"${run_dir}/walltime.txt"

        printf 'finish %s status=%s wall=%ss exit=%s\n' \
            "$run_id" "$status" "$wall_seconds" "$code"
    fi

    end_iso=$(date '+%Y-%m-%dT%H:%M:%S%z')
    printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
        "$run_id" "$method" "$noise_type" "$sig2" "$seed" "$status" \
        "$wall_seconds" "$start_iso" "$end_iso" "$host_name" \
        "${CUDA_VISIBLE_DEVICES:-<unset>}" "$run_dir" >>"$status_tsv"
done <"$run_list"

printf 'worker=%s/%s done assigned=%s status=%s\n' \
    "$worker_index" "$num_workers" "$assigned" "$worker_status"
exit "$worker_status"

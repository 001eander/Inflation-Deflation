#!/bin/bash
# Serial worker for one physical GPU inside the image-ood reproduction LSF job.
#
# Usage:
#   run_worker.sh <worker_index> <num_workers> <run_list> <worker_log> <status_tsv>
#
# Rows of <run_list> are assigned round-robin.  A run with an existing
# metrics.json is skipped (unless FORCE_RERUN=1).  Each run writes its full
# training log to logs/jobs/<job_tag>/w<worker>_<run_id>.log and its official
# artifacts under outputs/diagnostics/image_ood_repro/<kind>/<dataset>/<run_id>/.
set -uo pipefail

export UV_NO_SYNC=1
export UV_OFFLINE=1
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export DRY_RUN="${DRY_RUN:-0}"
export FORCE_RERUN="${FORCE_RERUN:-0}"

if (( $# != 5 )); then
    echo "usage: run_worker.sh <worker_index> <num_workers> <run_list> <worker_log> <status_tsv>" >&2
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
if ! [[ "$worker_index" =~ ^[0-9]+$ && "$num_workers" =~ ^[1-9][0-9]*$ ]]; then
    echo "invalid worker index/count: $worker_index/$num_workers" >&2
    exit 2
fi
if (( worker_index >= num_workers )); then
    echo "worker index out of range" >&2
    exit 2
fi

script_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
repo_root=${REPO_ROOT:-$(cd "${script_dir}/../../.." && pwd)}
output_root=${OUTPUT_ROOT:-${repo_root}/outputs/diagnostics/image_ood_repro}
data_root=${DATA_ROOT:-${IMAGE_OOD_DATA_ROOT:-/nfsshare/home/taotang/data}}
python_bin=${PYTHON_BIN:-${repo_root}/.venv/bin/python}
job_tag=${JOB_TAG:-manual_$$}
job_log_dir=${JOB_LOG_DIR:-${repo_root}/logs/jobs/${job_tag}}

cd "$repo_root" || exit 2
mkdir -p "$(dirname "$worker_log")" "$(dirname "$status_tsv")" \
    "$output_root" "$job_log_dir"
host_name=$(hostname)

exec >>"$worker_log" 2>&1
printf 'worker=%s/%s job_tag=%s host=%s cuda_visible_devices=%s\n' \
    "$worker_index" "$num_workers" "$job_tag" "$host_name" \
    "${CUDA_VISIBLE_DEVICES:-<unset>}"
printf 'repo_root=%s output_root=%s data_root=%s run_list=%s dry_run=%s\n' \
    "$repo_root" "$output_root" "$data_root" "$run_list" "$DRY_RUN"

if [[ ! -x "$python_bin" ]]; then
    echo "python not executable: $python_bin" >&2
    exit 2
fi

if [[ "$DRY_RUN" != "1" ]]; then
    preflight_log="${job_log_dir}/w${worker_index}_preflight.log"
    if "$python_bin" -c '
import sys
import torch

if not torch.cuda.is_available():
    sys.exit("torch.cuda.is_available() is False")
name = torch.cuda.get_device_name(0)
major, minor = torch.cuda.get_device_capability(0)
value = (torch.ones(1, device="cuda") + 1.0).item()
torch.cuda.synchronize()
print(f"cuda ok: {name} sm_{major}{minor} probe={value}")
' >"$preflight_log" 2>&1; then
        printf 'CUDA preflight: %s\n' "$(cat "$preflight_log")"
    else
        printf 'CUDA preflight FAILED on GPU %s:\n' "${CUDA_VISIBLE_DEVICES:-<unset>}"
        cat "$preflight_log"
        exit 1
    fi
fi

printf 'run_id\tkind\tdataset\tnoise\tvariance\tseed\tstatus\texit_code\twall_seconds\tstart\tend\thost\tgpu\trun_dir\n' \
    >"$status_tsv"

index=0
failed=0
while IFS=$'\t' read -r run_id kind dataset noise variance seed; do
    [[ -z "${run_id:-}" || "$run_id" =~ ^# ]] && continue
    if (( index % num_workers != worker_index )); then
        index=$((index + 1))
        continue
    fi
    index=$((index + 1))
    if [[ -z "${noise:-}" ]]; then noise=none; fi
    if [[ -z "${variance:-}" ]]; then variance=0; fi

    run_dir="${output_root}/${kind}/${dataset}/${run_id}"
    start_iso=$(date -Iseconds)
    start_epoch=$(date +%s)
    if [[ -f "${run_dir}/metrics.json" && "$FORCE_RERUN" != "1" ]]; then
        printf '%s\t%s\t%s\t%s\t%s\t%s\tskipped\t0\t0\t%s\t%s\t%s\t%s\t%s\n' \
            "$run_id" "$kind" "$dataset" "$noise" "$variance" "$seed" \
            "$start_iso" "$start_iso" "$host_name" "${CUDA_VISIBLE_DEVICES:-}" \
            "$run_dir" >>"$status_tsv"
        printf 'SKIP %s (already complete)\n' "$run_id"
        continue
    fi
    if [[ "$kind" == "nvp" ]]; then
        cmd=("$python_bin" -B -u "${script_dir}/train_nvp.py"
            --dataset "$dataset" --noise "$noise" --variance "$variance"
            --seed "$seed" --epochs 20 --batch-size 100
            --data-root "$data_root" --output-dir "$run_dir")
    elif [[ "$kind" == "mflow" ]]; then
        cmd=("$python_bin" -B -u "${script_dir}/train_mflow.py"
            --dataset "$dataset" --seed "$seed" --epochs-per-stage 10
            --batch-size 100 --data-root "$data_root" --output-dir "$run_dir")
    else
        printf 'unknown kind %s for run %s\n' "$kind" "$run_id"
        failed=1
        printf '%s\t%s\t%s\t%s\t%s\t%s\tfailed\t2\t0\t%s\t%s\t%s\t%s\t%s\n' \
            "$run_id" "$kind" "$dataset" "$noise" "$variance" "$seed" \
            "$start_iso" "$start_iso" "$host_name" "${CUDA_VISIBLE_DEVICES:-}" \
            "$run_dir" >>"$status_tsv"
        continue
    fi

    if [[ "$DRY_RUN" == "1" ]]; then
        printf 'DRY_RUN worker=%s run=%s cmd=%s\n' "$worker_index" "$run_id" "${cmd[*]}"
        printf '%s\t%s\t%s\t%s\t%s\t%s\tplanned\t0\t0\t%s\t%s\t%s\t%s\t%s\n' \
            "$run_id" "$kind" "$dataset" "$noise" "$variance" "$seed" \
            "$start_iso" "$start_iso" "$host_name" "${CUDA_VISIBLE_DEVICES:-}" \
            "$run_dir" >>"$status_tsv"
        continue
    fi

    mkdir -p "$run_dir"
    run_log="${job_log_dir}/w${worker_index}_${run_id}.log"
    printf 'START worker=%s run=%s gpu=%s dir=%s\n' \
        "$worker_index" "$run_id" "${CUDA_VISIBLE_DEVICES:-}" "$run_dir"
    "${cmd[@]}" >"$run_log" 2>&1
    code=$?
    end_iso=$(date -Iseconds)
    end_epoch=$(date +%s)
    wall=$((end_epoch - start_epoch))
    if [[ $code -eq 0 && -f "${run_dir}/metrics.json" ]]; then
        status=ok
    else
        status=failed
        failed=1
        printf 'FAILED worker=%s run=%s code=%s log=%s\n' \
            "$worker_index" "$run_id" "$code" "$run_log"
        tail -n 20 "$run_log" || true
    fi
    printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
        "$run_id" "$kind" "$dataset" "$noise" "$variance" "$seed" \
        "$status" "$code" "$wall" "$start_iso" "$end_iso" "$host_name" \
        "${CUDA_VISIBLE_DEVICES:-}" "$run_dir" >>"$status_tsv"
    printf 'END worker=%s run=%s status=%s code=%s wall=%ss\n' \
        "$worker_index" "$run_id" "$status" "$code" "$wall"
done <"$run_list"

printf 'worker=%s/%s finished failed=%s\n' "$worker_index" "$num_workers" "$failed"
if (( failed != 0 )); then
    exit 1
fi
exit 0

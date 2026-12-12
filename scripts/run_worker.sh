#!/bin/bash
# Serial worker for one GPU inside an LSF multi-GPU job.
#
# Usage:
#   run_worker.sh <worker_index> <num_workers> <run_list> <worker_log> <status_tsv>
#
# Rows of <run_list> are assigned round-robin by worker_index. The worker runs
# each assigned run serially, writes one log per attempt, appends one status row
# per run to <status_tsv>, and writes <run_dir>/walltime.txt for audit.
#
# A run that crashes, leaves incomplete artifacts, records a non-CUDA device in
# config.txt, or produces non-finite KS/density is retried once with the same
# seed. The official artifacts of the failed first attempt are moved to
# <run_dir>/attempt1_failed/ before the retry so the second attempt starts from
# a clean directory. A run that still fails is recorded as `failed` and the
# worker continues with the next run.
#
# Environment:
#   REPO_ROOT      repository root (default: parent of this script)
#   OUTPUT_ROOT    results root (default: outputs/sphere_correlated)
#   JOB_TAG        log tag, e.g. main_batch_1_<LSB_JOBID> (default: manual_<pid>)
#   JOB_LOG_DIR    per-job log directory (default: logs/jobs/<JOB_TAG>)
#   DRY_RUN=1      resolve runs and print commands without executing anything
#   FORCE_RERUN=1  rerun even when the official artifacts already exist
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

printf 'run_id\tmethod\tnoise_type\tsig2\tseed\tstatus\tattempts\twall_seconds\tstart\tend\thost\tcuda_visible_devices\tks\trun_dir\n' \
    >"$status_tsv"

artifacts=(config.txt checkpoint_best.pt KS_final.npy density_flow.npy)

# Validate the four official artifacts and print the KS scalar. Non-zero exit
# codes distinguish the failure kind so the worker log stays diagnosable:
#   1 unreadable/missing official artifact, 3 non-finite KS,
#   4 non-finite density, 5 config.txt does not record a CUDA device.
validate_outputs() {
    local run_dir=$1
    uv run --no-sync python - "$run_dir" <<'PY'
import pathlib
import sys

import numpy as np

run_dir = pathlib.Path(sys.argv[1])
config = (run_dir / "config.txt").read_text(encoding="utf-8", errors="replace")
if "device(type='cuda'" not in config:
    print(f"{run_dir}: config.txt does not record a CUDA device", file=sys.stderr)
    raise SystemExit(5)
ks = float(np.asarray(np.load(run_dir / "KS_final.npy")).reshape(-1)[0])
if not np.isfinite(ks):
    print(f"{run_dir}: non-finite KS {ks}", file=sys.stderr)
    raise SystemExit(3)
density = np.load(run_dir / "density_flow.npy")
if not np.all(np.isfinite(density)):
    print(f"{run_dir}: density_flow.npy contains NaN/Inf", file=sys.stderr)
    raise SystemExit(4)
print(repr(ks))
PY
}

missing_artifacts() {
    local run_dir=$1
    local missing=""
    for artifact in "${artifacts[@]}"; do
        if [[ ! -s "${run_dir}/${artifact}" ]]; then
            missing+=" ${artifact}"
        fi
    done
    printf '%s' "$missing"
}

write_walltime() {
    local run_dir=$1 run_status=$2 exit_code=$3 wall_seconds=$4
    local start_iso=$5 end_iso=$6 attempt=$7 attempt_ks=$8
    {
        printf 'run_id=%s\n' "$run_id"
        printf 'method=%s\n' "$method"
        printf 'output_dir=%s\n' "$run_dir"
        printf 'attempt=%s\n' "$attempt"
        printf 'status=%s\n' "$run_status"
        printf 'exit_code=%s\n' "$exit_code"
        printf 'wall_seconds=%s\n' "$wall_seconds"
        printf 'start=%s\n' "$start_iso"
        printf 'end=%s\n' "$end_iso"
        printf 'host=%s\n' "$host_name"
        printf 'cuda_visible_devices=%s\n' "${CUDA_VISIBLE_DEVICES:-<unset>}"
        printf 'slurm_array_task_id=%s\n' "$array_index"
        printf 'ks=%s\n' "${attempt_ks:-nan}"
    } >"${run_dir}/walltime.txt"
}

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

    # Skip only when the four official artifacts are present *and* the run
    # passes the same validation used after training. This makes a resubmitted
    # job pick up exactly the missing or invalid runs.
    if [[ "$force_rerun" != "1" ]]; then
        missing=$(missing_artifacts "$run_dir")
        if [[ -z "$missing" ]]; then
            if skip_ks=$(validate_outputs "$run_dir"); then
                printf 'skip %s: complete and valid artifacts in %s\n' \
                    "$run_id" "$run_dir"
                printf '%s\t%s\t%s\t%s\t%s\tskipped\t0\t0\t\t\t%s\t%s\t%s\t%s\n' \
                    "$run_id" "$method" "$noise_type" "$sig2" "$seed" \
                    "$host_name" "${CUDA_VISIBLE_DEVICES:-<unset>}" \
                    "$skip_ks" "$run_dir" >>"$status_tsv"
                continue
            fi
            printf 'run %s has all artifacts but failed validation; rerunning\n' \
                "$run_id"
        fi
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

    attempts=0
    total_wall=0
    first_start_iso=""
    last_end_iso=""
    final_status=""
    final_ks=""
    final_exit=0

    while :; do
        attempts=$((attempts + 1))
        attempt_suffix=""
        if (( attempts > 1 )); then
            attempt_suffix=".retry"
        fi
        run_log="${job_log_dir}/w${worker_index}_${run_id}${attempt_suffix}.log"
        start_iso=$(date '+%Y-%m-%dT%H:%M:%S%z')
        start_epoch=$(date +%s)
        if [[ -z "$first_start_iso" ]]; then
            first_start_iso=$start_iso
        fi

        if [[ "$dry_run" == "1" ]]; then
            printf 'DRY_RUN run %s attempt=%s: SLURM_ARRAY_TASK_ID=%s CUDA_VISIBLE_DEVICES=%s ' \
                "$run_id" "$attempts" "$array_index" "${CUDA_VISIBLE_DEVICES:-<unset>}"
            printf '%q ' "${cmd[@]}"
            printf '\n'
            final_status=dry-run
            break
        fi

        mkdir -p "$run_dir"
        printf 'start %s attempt=%s at %s; log=%s\n' \
            "$run_id" "$attempts" "$start_iso" "$run_log"
        if [[ "$method" == "fom" ]]; then
            "${cmd[@]}" >"$run_log" 2>&1
        else
            SLURM_ARRAY_TASK_ID="$array_index" "${cmd[@]}" >"$run_log" 2>&1
        fi
        code=$?
        final_exit=$code
        end_epoch=$(date +%s)
        attempt_wall=$((end_epoch - start_epoch))
        total_wall=$((total_wall + attempt_wall))
        end_iso=$(date '+%Y-%m-%dT%H:%M:%S%z')
        last_end_iso=$end_iso

        attempt_status=ok
        attempt_ks=""
        missing=$(missing_artifacts "$run_dir")
        if (( code != 0 )); then
            attempt_status=failed
            printf 'run %s attempt=%s exited with code %s\n' \
                "$run_id" "$attempts" "$code"
        elif [[ -n "$missing" ]]; then
            attempt_status=incomplete
            printf 'run %s attempt=%s exited 0 but is missing:%s\n' \
                "$run_id" "$attempts" "$missing"
        else
            if attempt_ks=$(validate_outputs "$run_dir"); then
                final_ks=$attempt_ks
            else
                attempt_status=invalid
                printf 'run %s attempt=%s failed output validation\n' \
                    "$run_id" "$attempts"
            fi
        fi

        write_walltime "$run_dir" "$attempt_status" "$code" "$attempt_wall" \
            "$start_iso" "$end_iso" "$attempts" "${attempt_ks:-}"

        if [[ "$attempt_status" == "ok" ]]; then
            final_status=ok
            printf 'finish %s attempt=%s status=ok wall=%ss ks=%s\n' \
                "$run_id" "$attempts" "$attempt_wall" "$final_ks"
            break
        fi

        printf 'attempt %s for %s ended status=%s exit=%s wall=%ss\n' \
            "$attempts" "$run_id" "$attempt_status" "$code" "$attempt_wall"

        if (( attempts >= 2 )); then
            final_status=failed
            printf 'run %s failed after %s attempts; continuing\n' \
                "$run_id" "$attempts"
            break
        fi

        # Keep the failed attempt's evidence inside the run directory (never in
        # logs/) and remove official artifacts so a half-written attempt cannot
        # be mistaken for a complete run.
        archive_dir="${run_dir}/attempt1_failed"
        mkdir -p "$archive_dir"
        for artifact in "${artifacts[@]}" checkpoint.pt walltime.txt; do
            if [[ -e "${run_dir}/${artifact}" ]]; then
                mv -f "${run_dir}/${artifact}" "$archive_dir/${artifact}"
            fi
        done
        printf 'retry %s with the same seed %s; failed attempt moved to %s\n' \
            "$run_id" "$seed" "$archive_dir"
    done

    if [[ "$dry_run" == "1" ]]; then
        printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
            "$run_id" "$method" "$noise_type" "$sig2" "$seed" \
            "$final_status" 0 0 "" "" "$host_name" \
            "${CUDA_VISIBLE_DEVICES:-<unset>}" "nan" "$run_dir" >>"$status_tsv"
        continue
    fi

    if [[ "$final_status" == "failed" ]]; then
        worker_status=1
    fi

    printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
        "$run_id" "$method" "$noise_type" "$sig2" "$seed" \
        "$final_status" "$attempts" "$total_wall" "$first_start_iso" \
        "$last_end_iso" "$host_name" "${CUDA_VISIBLE_DEVICES:-<unset>}" \
        "${final_ks:-nan}" "$run_dir" >>"$status_tsv"
done <"$run_list"

printf 'worker=%s/%s done assigned=%s status=%s\n' \
    "$worker_index" "$num_workers" "$assigned" "$worker_status"
exit "$worker_status"

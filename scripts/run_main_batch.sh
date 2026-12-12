#!/bin/bash
#BSUB -J main_batch
#BSUB -q gpu
# The account quota is 5 job slots, so four GPU workers share one LSF slot
# (probe 451407 verified -n 1 + -gpu num=4 exposes all four cards to torch).
#BSUB -n 1
#BSUB -gpu "num=4:mode=exclusive_process"
#BSUB -R "order[ut]"
#BSUB -R "span[hosts=1]"
# torch 2.6.0+cu118 ships cubins only up to sm_90 (no sm_89, no PTX), so L20
# nodes gpu14-18 (sm_89) cannot run this env. Also exclude 16G gpu09/gpu10.
#BSUB -R "select[hname!=gpu09&&hname!=gpu10&&hname!=gpu14&&hname!=gpu15&&hname!=gpu16&&hname!=gpu17&&hname!=gpu18]"
#BSUB -R "rusage[mem=16000]"
#BSUB -W 04:00
#BSUB -oo logs/lsf/main_batch_%J.out
#BSUB -eo logs/lsf/main_batch_%J.err
#
# Main batch: one chunk of the sphere/correlated sigma^2 sweep on 4 GPUs of one
# node, one serial worker per GPU. The submitter (scripts/submit_main_batch.sh)
# passes MAIN_BATCH_CHUNK=1..5 and MAIN_BATCH_GPUS=4 (or 2 after a placement
# fallback), and overrides -J/-n/-gpu/-oo/-eo on the bsub command line.
#
# Manual submission (only after user confirmation):
#   MAIN_BATCH_CHUNK=1 MAIN_BATCH_GPUS=4 bsub -J main_batch_1 -n 1 \
#       -gpu "num=4:mode=exclusive_process" \
#       -oo logs/lsf/main_batch_1_%J.out -eo logs/lsf/main_batch_1_%J.err \
#       < scripts/run_main_batch.sh
#
# Offline preflight without LSF:
#   MAIN_BATCH_CHUNK=1 MAIN_BATCH_GPUS=4 CUDA_VISIBLE_DEVICES=0,1,2,3 \
#       LSB_JOBID=local DRY_RUN=1 bash scripts/run_main_batch.sh
set -uo pipefail

export UV_NO_SYNC=1
export UV_OFFLINE=1
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export DRY_RUN="${DRY_RUN:-0}"
export FORCE_RERUN="${FORCE_RERUN:-0}"

chunk="${MAIN_BATCH_CHUNK:-}"
requested_gpus="${MAIN_BATCH_GPUS:-4}"

if [[ ! "$chunk" =~ ^[1-9][0-9]*$ ]]; then
    printf 'MAIN_BATCH_CHUNK must be a positive integer, got %q\n' "$chunk" >&2
    exit 2
fi
if [[ "$requested_gpus" != "2" && "$requested_gpus" != "4" ]]; then
    printf 'MAIN_BATCH_GPUS must be 2 or 4, got %q\n' "$requested_gpus" >&2
    exit 2
fi

repo_root="${LSB_SUBCWD:-$(pwd)}"
cd "$repo_root" || {
    printf 'cannot cd to repository root %s\n' "$repo_root" >&2
    exit 2
}
export REPO_ROOT="$repo_root"

job_tag="${LSB_JOBNAME:-main_batch}_${LSB_JOBID:-manual_$$}"
job_log_dir="${repo_root}/logs/jobs/${job_tag}"
export JOB_TAG="$job_tag"
export JOB_LOG_DIR="$job_log_dir"
run_list="${repo_root}/scripts/runs/main_batch.tsv"
export OUTPUT_ROOT="${OUTPUT_ROOT:-${repo_root}/outputs/sphere_correlated}"

for required in main_cluster.py main_fom.py "$run_list" scripts/run_worker.sh; do
    if [[ ! -f "$required" ]]; then
        printf 'missing required file: %s (cwd=%s)\n' "$required" "$(pwd)" >&2
        exit 2
    fi
done

mkdir -p logs/lsf "$job_log_dir" outputs/sphere_correlated

printf 'job=%s host=%s cwd=%s chunk=%s requested_gpus=%s job_log_dir=%s dry_run=%s force_rerun=%s\n' \
    "$job_tag" "$(hostname)" "$(pwd)" "$chunk" "$requested_gpus" \
    "$job_log_dir" "$DRY_RUN" "$FORCE_RERUN"
printf 'CUDA_VISIBLE_DEVICES=%s\n' "${CUDA_VISIBLE_DEVICES:-<unset>}"
if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader || true
fi

if [[ -z "${CUDA_VISIBLE_DEVICES:-}" ]]; then
    printf 'LSF did not export CUDA_VISIBLE_DEVICES; refusing to guess GPU ids\n' >&2
    exit 2
fi

IFS=',' read -r -a gpus <<<"$CUDA_VISIBLE_DEVICES"
if (( ${#gpus[@]} != requested_gpus )); then
    printf 'expected %s allocated GPUs, got %s: %s\n' \
        "$requested_gpus" "${#gpus[@]}" "$CUDA_VISIBLE_DEVICES" >&2
    exit 2
fi
printf 'physical GPUs: %s\n' "${gpus[*]}"
original_gpu_ids="$CUDA_VISIBLE_DEVICES"
# Match the known-good cluster pattern: clear the job-level filter before each
# child gets exactly one physical device id.
unset CUDA_VISIBLE_DEVICES

# Materialise the chunk as a 9-column run list for run_worker.sh. The static
# list stays the single source of truth; nothing is generated outside logs/.
chunk_run_list="${job_log_dir}/runs.tsv"
awk -F'\t' -v chunk="$chunk" '
    BEGIN { OFS = "\t" }
    /^[[:space:]]*#/ || NF == 0 { next }
    NF != 10 { printf "malformed run list row: %s\n", $0 > "/dev/stderr"; exit 3 }
    $10 == chunk { print $1, $2, $3, $4, $5, $6, $7, $8, $9 }
' "$run_list" >"$chunk_run_list"
awk_status=$?
if (( awk_status != 0 )); then
    printf 'failed to build chunk run list from %s\n' "$run_list" >&2
    exit 2
fi

expected_rows=$(awk -F'\t' -v chunk="$chunk" \
    '!/^[[:space:]]*#/ && NF == 10 && $10 == chunk { count++ } END { print count + 0 }' \
    "$run_list")
actual_rows=$(wc -l <"$chunk_run_list")
if (( expected_rows == 0 || actual_rows != expected_rows )); then
    printf 'chunk %s has expected_rows=%s actual_rows=%s; refusing to run\n' \
        "$chunk" "$expected_rows" "$actual_rows" >&2
    exit 2
fi
printf 'chunk %s: %s runs from %s\n' "$chunk" "$expected_rows" "$run_list"

pids=()
trap 'kill "${pids[@]}" 2>/dev/null || true' TERM INT

for i in "${!gpus[@]}"; do
    worker_log="${job_log_dir}/w${i}.log"
    status_tsv="${job_log_dir}/w${i}.tsv"
    printf 'launch worker %s on physical GPU %s\n' "$i" "${gpus[$i]}"
    CUDA_VISIBLE_DEVICES="${gpus[$i]}" \
        bash "${repo_root}/scripts/run_worker.sh" \
        "$i" "${#gpus[@]}" "$chunk_run_list" "$worker_log" "$status_tsv" &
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
{
    printf 'run_id\tmethod\tnoise_type\tsig2\tseed\tstatus\tattempts\twall_seconds\tstart\tend\thost\tcuda_visible_devices\tks\trun_dir\tchunk\tjob_tag\n'
    for f in "${job_log_dir}"/w*.tsv; do
        [[ -f "$f" ]] || continue
        tail -n +2 "$f" | awk -v c="$chunk" -v t="$job_tag" \
            'BEGIN { FS = OFS = "\t" } { print $0, c, t }'
    done
} >"$manifest"
printf 'manifest: %s\n' "$manifest"

manifest_rows=$(( $(wc -l <"$manifest") - 1 ))
summary="${job_log_dir}/summary.txt"
{
    printf 'job_tag\t%s\n' "$job_tag"
    printf 'chunk\t%s\n' "$chunk"
    printf 'requested_gpus\t%s\n' "$requested_gpus"
    printf 'expected_runs\t%s\n' "$expected_rows"
    printf 'manifest_rows\t%s\n' "$manifest_rows"
    printf 'host\t%s\n' "$(hostname)"
    printf 'cuda_visible_devices\t%s\n' "$original_gpu_ids"
    awk -F'\t' 'NR > 1 { count[$6]++ } END { for (s in count) printf "status_%s\t%s\n", s, count[s] }' \
        "$manifest"
} >"$summary"

if (( manifest_rows != expected_rows )); then
    printf 'manifest rows %s != expected %s; chunk is incomplete\n' \
        "$manifest_rows" "$expected_rows" | tee -a "$summary" >&2
    status=2
fi

printf 'job %s chunk %s finished with status %s\n' "$job_tag" "$chunk" "$status"
exit "$status"

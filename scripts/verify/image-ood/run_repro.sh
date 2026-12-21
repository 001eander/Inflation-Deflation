#!/bin/bash
#BSUB -J image_repro
#BSUB -q gpu
#BSUB -n 1
#BSUB -gpu "num=4:mode=exclusive_process"
#BSUB -R "span[hosts=1]"
# torch 2.6.0+cu118 has cubins up to sm_90 (no sm_89), so exclude L20 nodes
# gpu14-18; exclude 16G gpu09/gpu10 to keep memory headroom.
#BSUB -R "select[hname!=gpu09&&hname!=gpu10&&hname!=gpu14&&hname!=gpu15&&hname!=gpu16&&hname!=gpu17&&hname!=gpu18]"
#BSUB -R "rusage[mem=24000]"
#BSUB -W 1440
#BSUB -oo logs/lsf/image_repro_%J.out
#BSUB -eo logs/lsf/image_repro_%J.err
#
# Reproduction of key PR #8 image-ood experiments on CIFAR-10 and SVHN:
# 36 Real NVP runs (6 conditions x 3 seeds x 2 datasets) and 6 M-flow models.
#
# Submit from the repository root after user confirmation:
#   mkdir -p logs/lsf && bsub < scripts/verify/image-ood/run_repro.sh
#
# Offline dry run without LSF (prints commands only):
#   DRY_RUN=1 CUDA_VISIBLE_DEVICES=0,1,2,3 LSB_JOBID=local \
#       bash scripts/verify/image-ood/run_repro.sh
set -uo pipefail

export UV_NO_SYNC=1
export UV_OFFLINE=1
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4

repo_root="${LSB_SUBCWD:-$(pwd)}"
cd "$repo_root" || { echo "cannot cd to $repo_root" >&2; exit 2; }
script_dir="${repo_root}/scripts/verify/image-ood"
run_list="${script_dir}/runs.tsv"
output_root="${OUTPUT_ROOT:-${repo_root}/outputs/diagnostics/image_ood_repro}"
data_root="${DATA_ROOT:-${IMAGE_OOD_DATA_ROOT:-/nfsshare/home/taotang/data}}"
requested_gpus=4

for required in "${script_dir}/run_worker.sh" "$run_list" \
    "${repo_root}/.venv/bin/python" \
    "${data_root}/cifar-10-batches-py/test_batch" \
    "${data_root}/svhn/train_32x32.mat" \
    "${data_root}/svhn/test_32x32.mat"; do
    if [[ ! -e "$required" ]]; then
        echo "missing required file: $required" >&2
        exit 2
    fi
done

job_tag="${LSB_JOBNAME:-image_repro}_${LSB_JOBID:-manual_$$}"
job_log_dir="${repo_root}/logs/jobs/${job_tag}"
export REPO_ROOT="$repo_root"
export OUTPUT_ROOT="$output_root"
export DATA_ROOT="$data_root"
export JOB_TAG="$job_tag"
export JOB_LOG_DIR="$job_log_dir"
mkdir -p logs/lsf "$job_log_dir" "$output_root"
echo "job=${job_tag} host=$(hostname) cwd=$(pwd) output_root=${output_root} dry_run=${DRY_RUN:-0}"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-<unset>}"

if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader || true
fi

if [[ -z "${CUDA_VISIBLE_DEVICES:-}" ]]; then
    echo "LSF did not export CUDA_VISIBLE_DEVICES; refusing to guess GPU ids" >&2
    exit 2
fi
IFS=',' read -r -a gpus <<<"$CUDA_VISIBLE_DEVICES"
if (( ${#gpus[@]} != requested_gpus )); then
    echo "expected ${requested_gpus} GPUs, got ${#gpus[@]}: ${CUDA_VISIBLE_DEVICES}" >&2
    exit 2
fi
original_gpu_ids="$CUDA_VISIBLE_DEVICES"
unset CUDA_VISIBLE_DEVICES
printf 'physical GPUs: %s\n' "${gpus[*]}"

pids=()
trap 'kill "${pids[@]}" 2>/dev/null || true' TERM INT
for i in "${!gpus[@]}"; do
    worker_log="${job_log_dir}/w${i}.log"
    status_tsv="${job_log_dir}/w${i}.tsv"
    CUDA_VISIBLE_DEVICES="${gpus[$i]}" \
        bash "${script_dir}/run_worker.sh" \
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
{
    printf 'run_id\tkind\tdataset\tnoise\tvariance\tseed\tstatus\texit_code\twall_seconds\tstart\tend\thost\tgpu\trun_dir\n'
    for f in "${job_log_dir}"/w*.tsv; do
        [[ -f "$f" ]] || continue
        tail -n +2 "$f"
    done
} >"$manifest"
expected_rows=$(awk '!/^[[:space:]]*#/ && NF > 0 {count++} END {print count + 0}' "$run_list")
actual_rows=$(( $(wc -l <"$manifest") - 1 ))
summary="${job_log_dir}/summary.txt"
{
    printf 'job_tag\t%s\n' "$job_tag"
    printf 'host\t%s\n' "$(hostname)"
    printf 'cuda_visible_devices\t%s\n' "$original_gpu_ids"
    printf 'expected_rows\t%s\n' "$expected_rows"
    printf 'manifest_rows\t%s\n' "$actual_rows"
    awk -F'\t' 'NR > 1 {count[$7]++} END {for (s in count) printf "status_%s\t%s\n", s, count[s]}' "$manifest"
} >"$summary"
cat "$summary"
if (( actual_rows != expected_rows )); then
    echo "manifest rows ${actual_rows} != expected ${expected_rows}" >&2
    status=2
fi
echo "manifest: ${manifest}"
echo "job ${job_tag} finished with status ${status}"
exit "$status"

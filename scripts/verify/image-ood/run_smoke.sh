#!/bin/bash
#BSUB -J image_repro_smoke
#BSUB -q gpu
#BSUB -n 1
#BSUB -gpu "num=1:mode=exclusive_process"
#BSUB -R "select[hname!=gpu09&&hname!=gpu10&&hname!=gpu14&&hname!=gpu15&&hname!=gpu16&&hname!=gpu17&&hname!=gpu18]"
#BSUB -R "rusage[mem=24000]"
#BSUB -W 120
#BSUB -oo logs/lsf/image_repro_smoke_%J.out
#BSUB -eo logs/lsf/image_repro_smoke_%J.err
#
# One-GPU smoke test for the image-ood reproduction: data split sizes, flow
# shapes, per-step timings, Jacobian speed, then two full CIFAR-10 runs
# (Real NVP no-noise seed 0 and M-flow seed 0) to validate the end-to-end path.
set -uo pipefail

export UV_NO_SYNC=1 UV_OFFLINE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4

repo_root="${LSB_SUBCWD:-$(pwd)}"
cd "$repo_root" || exit 2
script_dir="${repo_root}/scripts/verify/image-ood"
output_root="${repo_root}/outputs/diagnostics/image_ood_repro"
data_root="${DATA_ROOT:-${IMAGE_OOD_DATA_ROOT:-/nfsshare/home/taotang/data}}"
python_bin="${repo_root}/.venv/bin/python"
job_tag="${LSB_JOBNAME:-image_repro_smoke}_${LSB_JOBID:-manual_$$}"
job_log_dir="${repo_root}/logs/jobs/${job_tag}"
mkdir -p "$job_log_dir" "$output_root" logs/lsf
echo "job=${job_tag} host=$(hostname) cuda=${CUDA_VISIBLE_DEVICES:-unset}"

"$python_bin" -B -u "${script_dir}/smoke_check.py" --data-root "$data_root" \
    >"${job_log_dir}/smoke_check.log" 2>&1
code=$?
cat "${job_log_dir}/smoke_check.log"
if (( code != 0 )); then
    echo "smoke_check failed with code ${code}" >&2
    exit "$code"
fi

run_nvp() {
    local run_id="cifar10_id1_none_var0_seed0_ep20"
    local run_dir="${output_root}/nvp/cifar10/${run_id}"
    if [[ -f "${run_dir}/metrics.json" ]]; then
        echo "skip $run_id"
        return 0
    fi
    mkdir -p "$run_dir"
    echo "start $run_id"
    "$python_bin" -B -u "${script_dir}/train_nvp.py" \
        --dataset cifar10 --noise none --variance 0 --seed 0 \
        --epochs 20 --batch-size 100 --data-root "$data_root" \
        --output-dir "$run_dir" \
        >"${job_log_dir}/w0_${run_id}.log" 2>&1
}

run_mflow() {
    local run_id="cifar10_id1_mflow_d64_seed0"
    local run_dir="${output_root}/mflow/cifar10/${run_id}"
    if [[ -f "${run_dir}/metrics.json" ]]; then
        echo "skip $run_id"
        return 0
    fi
    mkdir -p "$run_dir"
    echo "start $run_id"
    "$python_bin" -B -u "${script_dir}/train_mflow.py" \
        --dataset cifar10 --seed 0 --epochs-per-stage 10 --batch-size 100 \
        --data-root "$data_root" --output-dir "$run_dir" \
        >"${job_log_dir}/w0_${run_id}.log" 2>&1
}

status=0
run_nvp || status=$?
tail -n 3 "${job_log_dir}/w0_cifar10_id1_none_var0_seed0_ep20.log" || true
if (( status == 0 )); then
    run_mflow || status=$?
    tail -n 3 "${job_log_dir}/w0_cifar10_id1_mflow_d64_seed0.log" || true
fi
echo "smoke job ${job_tag} finished status=${status}"
exit "$status"

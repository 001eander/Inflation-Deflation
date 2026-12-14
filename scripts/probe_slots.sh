#!/bin/bash
#BSUB -J probe_slots
#BSUB -q gpu
#BSUB -n 1
#BSUB -gpu "num=4:mode=exclusive_process"
#BSUB -R "order[ut]"
#BSUB -R "span[hosts=1]"
# torch 2.6.0+cu118 has no sm_89 cubin/PTX; exclude L20 gpu14-18 and 16G gpu09/10.
#BSUB -R "select[hname!=gpu09&&hname!=gpu10&&hname!=gpu14&&hname!=gpu15&&hname!=gpu16&&hname!=gpu17&&hname!=gpu18]"
#BSUB -R "rusage[mem=16000]"
#BSUB -W 00:05
#BSUB -oo logs/lsf/probe_slots_%J.out
#BSUB -eo logs/lsf/probe_slots_%J.err
#
# One-off probe: does this LSF accept -n 1 together with -gpu num=4, and does
# torch see all four GPUs from a single slot?  If yes, five 4-GPU jobs fit in the
# account's 5 job-slot budget. If not, the main batch must run 4-GPU jobs one at
# a time.
#
# Submit only after user confirmation:
#   bsub < scripts/probe_slots.sh
set -uo pipefail

cd "${LSB_SUBCWD:-$(pwd)}" || exit 2
export UV_NO_SYNC=1
export UV_OFFLINE=1

printf 'job=%s host=%s CUDA_VISIBLE_DEVICES=%s LSB_DJOB_NUMPROC=%s\n' \
    "${LSB_JOBNAME:-probe_slots}_${LSB_JOBID:-manual}" "$(hostname)" \
    "${CUDA_VISIBLE_DEVICES:-<unset>}" "${LSB_DJOB_NUMPROC:-<unset>}"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader || true
echo '--- torch view ---'
uv run --no-sync python - <<'PY'
import os

import torch

visible = os.environ.get("CUDA_VISIBLE_DEVICES", "<unset>")
count = torch.cuda.device_count()
print(f"CUDA_VISIBLE_DEVICES={visible}")
print(f"torch.cuda.device_count()={count}")
for index in range(count):
    name = torch.cuda.get_device_name(index)
    major, minor = torch.cuda.get_device_capability(index)
    value = (torch.ones(1, device=f"cuda:{index}") + 1.0).item()
    print(f"cuda:{index}: {name} sm_{major}{minor} probe={value}")
if count != 4:
    raise SystemExit(f"expected 4 GPUs on one slot, torch sees {count}")
PY

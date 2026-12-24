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

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=scripts/image_generation/full_experiment_common.sh
source "${SCRIPT_DIR}/full_experiment_common.sh"

run_full_experiment \
    "cifar10-full" \
    "cifar10" \
    "cifar10_full" \
    "VARIANCES, N_SAMPLES, DIMS, SEEDS, MATCH_MODES, ALPHAS, EVALUATE_TEST, INCEPTION_WEIGHTS" \
    "$@"

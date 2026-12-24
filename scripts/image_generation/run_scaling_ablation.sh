#!/bin/bash
#BSUB -J imagegen_ablate
#BSUB -q gpu
#BSUB -n 1
#BSUB -gpu "num=1:mode=exclusive_process"
# torch 2.6.0+cu118 ships cubins up to sm_90 (no sm_89/sm_89 PTX), so L20
# nodes gpu14-gpu18 cannot run this env. Also exclude 16G gpu09/gpu10.
#BSUB -R "select[hname!=gpu09&&hname!=gpu10&&hname!=gpu14&&hname!=gpu15&&hname!=gpu16&&hname!=gpu17&&hname!=gpu18]"
#BSUB -R "rusage[mem=48000]"
#BSUB -W 02:00
#BSUB -oo logs/lsf/imagegen_ablation_%J.out
#BSUB -eo logs/lsf/imagegen_ablation_%J.err
#
# Scaling ablation at S=5: scale one component / axis at a time and run the
# A/B/C pilot (variance 0.1, n_samples=1024, seed 0) on MNIST D=64 and
# CIFAR-10 D=32. Baseline S=1 and joint S=5 already exist.
#
# Arms:
#   codec_width   codec hidden (1280,640), epochs 10 ; flow baseline
#   codec_epochs  codec hidden (256,128),  epochs 50 ; flow baseline
#   codec_both     codec hidden (1280,640), epochs 50 ; flow baseline
#   flow_width    flow hidden 320, layers 4, epochs 10  ; codec baseline
#   flow_epochs   flow hidden 64,  layers 4, epochs 50  ; codec baseline
#   flow_depth    flow hidden 64,  layers 20, epochs 10 ; codec baseline
#   flow_both     flow hidden 320, layers 4, epochs 50  ; codec baseline
#   flow_depth_epochs flow hidden 64, layers 20, epochs 50 ; codec baseline
#
# Submit (from repository root):
#   bsub -J imagegen_ab_codec_both -env "ARM=codec_both" < scripts/image_generation/run_scaling_ablation.sh
#
# Offline dry-run:
#   ARM=codec_both bash scripts/image_generation/run_scaling_ablation.sh --dry-run
set -uo pipefail

MAIN="/nfsshare/home/taotang/workspace/Inflation-Deflation"
cd "$MAIN" || { echo "cannot cd to $MAIN" >&2; exit 2; }

ARM="${ARM:-}"
DRY_RUN=0
for arg in "$@"; do
    case "$arg" in
        --dry-run) DRY_RUN=1 ;;
        --arm=*) ARM="${arg#*=}" ;;
        *) ARM="$arg" ;;
    esac
done

CODE_H="256,128"; CODE_EP=10
FLOW_H=64; FLOW_L=4; FLOW_EP=10
case "$ARM" in
    codec_width)  CODE_H="1280,640" ;;
    codec_epochs) CODE_EP=50 ;;
    codec_both)   CODE_H="1280,640"; CODE_EP=50 ;;
    flow_width)   FLOW_H=320 ;;
    flow_epochs)  FLOW_EP=50 ;;
    flow_depth)   FLOW_L=20 ;;
    flow_both)    FLOW_H=320; FLOW_EP=50 ;;
    flow_depth_epochs) FLOW_L=20; FLOW_EP=50 ;;
    *)
        echo "unknown ARM '${ARM}'; expected codec_width|codec_epochs|codec_both|flow_width|flow_epochs|flow_depth|flow_both|flow_depth_epochs" >&2
        exit 2
        ;;
esac

OUT_ROOT="$MAIN/outputs/diagnostics/image_generation_ablation/$ARM"
ANA_ROOT="$MAIN/outputs/analysis/image_generation_ablation/$ARM"
LOGS_ROOT="$MAIN/logs/jobs"
EXTRACTOR_MNIST="$MAIN/outputs/diagnostics/image_generation/extractors/mnist_cnn_v1"
EXTRACTOR_CIFAR="$MAIN/outputs/diagnostics/image_generation/extractors/cifar10_inception_v3"
PY="$MAIN/.venv/bin/python"
JOB_TAG="${LSB_JOBNAME:-imagegen_ab_${ARM}}_${LSB_JOBID:-local_$$}"
JOB_LOG_DIR="${LOGS_ROOT}/${JOB_TAG}"

if [[ ! -x "$PY" ]]; then
    echo "python interpreter not found: $PY" >&2
    exit 2
fi
if [[ ! -d "$EXTRACTOR_MNIST" || ! -d "$EXTRACTOR_CIFAR" ]]; then
    echo "missing frozen extractor directory" >&2
    exit 2
fi

export UV_NO_SYNC=1
export UV_OFFLINE=1
export PYTHONUNBUFFERED=1

echo "job=$JOB_TAG host=$(hostname) arm=$ARM codec_hidden=$CODE_H codec_epochs=$CODE_EP flow_hidden=$FLOW_H flow_layers=$FLOW_L flow_epochs=$FLOW_EP"
echo "output_root=$OUT_ROOT analysis_root=$ANA_ROOT"

if [[ "$DRY_RUN" == "1" ]]; then
    for spec in "mnist-pilot:mnist:64:$EXTRACTOR_MNIST" "cifar10-pilot:cifar10:32:$EXTRACTOR_CIFAR"; do
        IFS=: read -r preset dataset dim extractor_dir <<< "$spec"
        echo "dry_run: $PY -B -u -m image_generation run --preset $preset --dataset $dataset --latent-dim $dim --seed 0 --variances 0.1 --n-samples 1024 --codec-hidden-dims $CODE_H --codec-epochs $CODE_EP --flow-hidden-dim $FLOW_H --flow-n-layers $FLOW_L --flow-epochs $FLOW_EP --extractor-dir $extractor_dir --no-eval-memory-check --output-root $OUT_ROOT --logs-root $LOGS_ROOT --analysis-root $ANA_ROOT --job-tag <tag> --device auto --report-tag ablation_${ARM}_${dataset}_D${dim}_seed0 --skip-existing"
    done
    echo "dry_run complete; no training was run"
    exit 0
fi

mkdir -p "$MAIN/logs/lsf" "$JOB_LOG_DIR" "$OUT_ROOT" "$ANA_ROOT"

overall=0
run_case() {
    local preset="$1" dataset="$2" dim="$3" extractor_dir="$4"
    local report_tag="ablation_${ARM}_${dataset}_D${dim}_seed0"
    local log_file="$JOB_LOG_DIR/w0_${dataset}.log"
    "$PY" -B -u -m image_generation run \
        --preset "$preset" \
        --dataset "$dataset" \
        --latent-dim "$dim" \
        --seed 0 \
        --variances 0.1 \
        --n-samples 1024 \
        --codec-hidden-dims "$CODE_H" \
        --codec-epochs "$CODE_EP" \
        --flow-hidden-dim "$FLOW_H" \
        --flow-n-layers "$FLOW_L" \
        --flow-epochs "$FLOW_EP" \
        --extractor-dir "$extractor_dir" \
        --no-eval-memory-check \
        --output-root "$OUT_ROOT" \
        --logs-root "$LOGS_ROOT" \
        --analysis-root "$ANA_ROOT" \
        --job-tag "$JOB_TAG" \
        --device auto \
        --report-tag "$report_tag" \
        --skip-existing 2>&1 | tee "$log_file"
    local code=${PIPESTATUS[0]}
    if [[ "$code" != "0" ]]; then overall=1; fi
    echo "case arm=$ARM dataset=$dataset D=$dim status=$([[ $code == 0 ]] && echo ok || echo failed) exit=$code report=$ANA_ROOT/$report_tag"
}

run_case "mnist-pilot" "mnist" 64 "$EXTRACTOR_MNIST"
run_case "cifar10-pilot" "cifar10" 32 "$EXTRACTOR_CIFAR"

echo "arm=$ARM finished status=$overall"
exit "$overall"

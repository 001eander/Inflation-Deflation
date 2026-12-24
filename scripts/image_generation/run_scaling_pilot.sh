#!/bin/bash
#BSUB -J imagegen_scale
#BSUB -q gpu
#BSUB -n 1
#BSUB -gpu "num=1:mode=exclusive_process"
# torch 2.6.0+cu118 ships cubins up to sm_90 (no sm_89/sm_89 PTX), so L20
# nodes gpu14-gpu18 cannot run this env. Also exclude 16G gpu09/gpu10.
#BSUB -R "select[hname!=gpu09&&hname!=gpu10&&hname!=gpu14&&hname!=gpu15&&hname!=gpu16&&hname!=gpu17&&hname!=gpu18]"
#BSUB -R "rusage[mem=48000]"
#BSUB -W 06:00
#BSUB -oo logs/lsf/imagegen_scaling_%J.out
#BSUB -eo logs/lsf/imagegen_scaling_%J.err
#
# Scaling pilot: S = 2, 5, 10 relative to the locked baseline:
#   codec hidden dims (256,128) -> (256*S, 128*S), codec epochs 10 -> 10*S
#   flow hidden_dim 64 -> 64*S, flow n_layers stays 4, flow epochs 10 -> 10*S
# Runs the A/B/C pilot (variance 0.1, n_samples=1024, seed 0) on:
#   MNIST D=64  (flow bottleneck in baseline)
#   CIFAR-10 D=32 (codec/reconstruction bottleneck in baseline)
# Reuses the existing frozen feature extractors, writes diagnostics to
# outputs/diagnostics/image_generation_scaling/s<S> and analysis to
# outputs/analysis/image_generation_scaling/s<S>.
#
# Submit (from repository root):
#   SCALE=2  bsub -J imagegen_scale2  -env "SCALE=2"  < scripts/image_generation/run_scaling_pilot.sh
#   SCALE=5  bsub -J imagegen_scale5  -env "SCALE=5"  < scripts/image_generation/run_scaling_pilot.sh
#   SCALE=10 bsub -J imagegen_scale10 -env "SCALE=10" < scripts/image_generation/run_scaling_pilot.sh
#
# Offline dry-run (prints commands, trains nothing):
#   SCALE=2 bash scripts/image_generation/run_scaling_pilot.sh --dry-run
set -uo pipefail

MAIN="/nfsshare/home/taotang/workspace/Inflation-Deflation"
cd "$MAIN" || { echo "cannot cd to $MAIN" >&2; exit 2; }

SCALE="${SCALE:-}"
DRY_RUN=0
for arg in "$@"; do
    case "$arg" in
        --dry-run) DRY_RUN=1 ;;
        --scale=*) SCALE="${arg#*=}" ;;
        *)
            if [[ "$arg" =~ ^(2|5|10)$ ]]; then
                SCALE="$arg"
            else
                echo "unknown argument: $arg" >&2
                exit 2
            fi
            ;;
    esac
done
if [[ ! "$SCALE" =~ ^(2|5|10)$ ]]; then
    echo "SCALE must be 2, 5 or 10 (got '${SCALE}')" >&2
    exit 2
fi

EPOCHS=$((10 * SCALE))
CODEC_HIDDEN="$((256 * SCALE)),$((128 * SCALE))"
FLOW_HIDDEN="$((64 * SCALE))"
FLOW_LAYERS=4

OUT_ROOT="$MAIN/outputs/diagnostics/image_generation_scaling/s${SCALE}"
ANA_ROOT="$MAIN/outputs/analysis/image_generation_scaling/s${SCALE}"
LOGS_ROOT="$MAIN/logs/jobs"
EXTRACTOR_MNIST="$MAIN/outputs/diagnostics/image_generation/extractors/mnist_cnn_v1"
EXTRACTOR_CIFAR="$MAIN/outputs/diagnostics/image_generation/extractors/cifar10_inception_v3"
PY="$MAIN/.venv/bin/python"
JOB_TAG="${LSB_JOBNAME:-imagegen_scale${SCALE}}_${LSB_JOBID:-local_$$}"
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

echo "job=$JOB_TAG host=$(hostname) scale=$SCALE epochs=$EPOCHS codec_hidden=$CODEC_HIDDEN flow_hidden=$FLOW_HIDDEN flow_layers=$FLOW_LAYERS"
echo "output_root=$OUT_ROOT analysis_root=$ANA_ROOT"

if [[ "$DRY_RUN" == "1" ]]; then
    echo "dry_run command: $PY -B -u -m image_generation run --preset mnist-pilot --latent-dim 64 --seed 0 --variances 0.1 --n-samples 1024 --codec-hidden-dims $CODEC_HIDDEN --codec-epochs $EPOCHS --flow-hidden-dim $FLOW_HIDDEN --flow-n-layers $FLOW_LAYERS --flow-epochs $EPOCHS --extractor-dir $EXTRACTOR_MNIST --output-root $OUT_ROOT --logs-root $LOGS_ROOT --analysis-root $ANA_ROOT --job-tag <tag> --device auto --report-tag scale${SCALE}_mnist_D64_seed0 --skip-existing"
    echo "dry_run command: $PY -B -u -m image_generation run --preset cifar10-pilot --latent-dim 32 --seed 0 --variances 0.1 --n-samples 1024 --codec-hidden-dims $CODEC_HIDDEN --codec-epochs $EPOCHS --flow-hidden-dim $FLOW_HIDDEN --flow-n-layers $FLOW_LAYERS --flow-epochs $EPOCHS --extractor-dir $EXTRACTOR_CIFAR --output-root $OUT_ROOT --logs-root $LOGS_ROOT --analysis-root $ANA_ROOT --job-tag <tag> --device auto --report-tag scale${SCALE}_cifar10_D32_seed0 --skip-existing"
    echo "dry_run complete; no training was run"
    exit 0
fi

mkdir -p "$MAIN/logs/lsf" "$JOB_LOG_DIR" "$OUT_ROOT" "$ANA_ROOT"
GPU_NAME="$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1 || true)"
if [[ -z "$GPU_NAME" ]]; then GPU_NAME="unknown"; fi

# Keep the CLI-owned manifest.tsv intact; record the scaling-level summary in
# a separate file so both schemas stay readable.
MANIFEST="$JOB_LOG_DIR/scaling_summary.tsv"
if [[ ! -f "$MANIFEST" ]]; then
    printf 'job_tag\tdataset\tD\tseed\tscale\tepochs\tcodec_hidden\tflow_hidden\tflow_layers\tstatus\texit_code\twall_s\thost\tgpu\treport_dir\n' > "$MANIFEST"
fi

overall=0
run_case() {
    local preset="$1" dataset="$2" dim="$3" extractor_dir="$4"
    local report_tag="scale${SCALE}_${dataset}_D${dim}_seed0"
    local log_file="$JOB_LOG_DIR/w0_${dataset}.log"
    local started ended wall status code
    started="$(date +%s)"
    "$PY" -B -u -m image_generation run \
        --preset "$preset" \
        --dataset "$dataset" \
        --latent-dim "$dim" \
        --seed 0 \
        --variances 0.1 \
        --n-samples 1024 \
        --codec-hidden-dims "$CODEC_HIDDEN" \
        --codec-epochs "$EPOCHS" \
        --flow-hidden-dim "$FLOW_HIDDEN" \
        --flow-n-layers "$FLOW_LAYERS" \
        --flow-epochs "$EPOCHS" \
        --extractor-dir "$extractor_dir" \
        --output-root "$OUT_ROOT" \
        --logs-root "$LOGS_ROOT" \
        --analysis-root "$ANA_ROOT" \
        --job-tag "$JOB_TAG" \
        --device auto \
        --report-tag "$report_tag" \
        --skip-existing 2>&1 | tee "$log_file"
    code=${PIPESTATUS[0]}
    ended="$(date +%s)"
    wall=$((ended - started))
    if [[ "$code" == "0" ]]; then status="ok"; else status="failed"; overall=1; fi
    printf '%s\t%s\t%s\t0\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
        "$JOB_TAG" "$dataset" "$dim" "$SCALE" "$EPOCHS" "$CODEC_HIDDEN" "$FLOW_HIDDEN" "$FLOW_LAYERS" \
        "$status" "$code" "$wall" "$(hostname)" "$GPU_NAME" "$ANA_ROOT/$report_tag" >> "$MANIFEST"
    echo "case dataset=$dataset D=$dim status=$status exit=$code wall_s=$wall log=$log_file"
}

run_case "mnist-pilot" "mnist" 64 "$EXTRACTOR_MNIST"
run_case "cifar10-pilot" "cifar10" 32 "$EXTRACTOR_CIFAR"

echo "scale=$SCALE finished status=$overall"
exit "$overall"

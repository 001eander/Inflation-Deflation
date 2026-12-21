"""CLI command: orchestrate the MNIST/CIFAR-10 A–C pilot presets."""

from __future__ import annotations

import argparse

from image_generation.artifacts import (
    DEFAULT_ANALYSIS_ROOT,
    DEFAULT_LOGS_ROOT,
    DEFAULT_OUTPUT_ROOT,
)
from image_generation.data import DEFAULT_DATA_ROOT, SPLIT_SEED, VAL_FRACTION
from image_generation.experiments import (
    CIFAR10_PILOT_VARIANCES,
    MNIST_PILOT_VARIANCES,
    PRESET_CIFAR10_PILOT,
    PRESET_MNIST_PILOT,
    run_cifar10_pilot,
    run_mnist_pilot,
)


def _handle_run(args: argparse.Namespace) -> int:
    options = vars(args)
    preset = str(options["preset"])
    if options.get("dataset") is None:
        options["dataset"] = "cifar10" if preset == PRESET_CIFAR10_PILOT else "mnist"
    if options.get("variances") is None:
        default_variances = (
            CIFAR10_PILOT_VARIANCES
            if options["dataset"] == "cifar10"
            else MNIST_PILOT_VARIANCES
        )
        options["variances"] = ",".join(str(value) for value in default_variances)
    if preset == PRESET_CIFAR10_PILOT:
        result = run_cifar10_pilot(options)
    else:
        result = run_mnist_pilot(options)
    summary = result["summary"]
    status = "ok" if result["exit_code"] == 0 else "failed"
    print(
        f"run {args.preset} status={status} rows={len(summary['rows'])} "
        f"anomalies={len(summary['anomalies'])} report_dir={result['report_dir']}"
    )
    if result["stage_failures"]:
        for failure in result["stage_failures"]:
            print(
                f"stage_failure stage={failure['stage']} "
                f"label={failure['label']} exit_code={failure['exit_code']}"
            )
    return int(result["exit_code"])


def register(subparsers: argparse._SubParsersAction) -> None:
    parser = subparsers.add_parser(
        "run",
        help=(
            "Run a pilot preset (extractor, codec, flows, samples, evaluation, "
            "summary) for mnist-pilot or cifar10-pilot"
        ),
    )
    parser.add_argument(
        "--preset",
        choices=(PRESET_MNIST_PILOT, PRESET_CIFAR10_PILOT),
        default=PRESET_MNIST_PILOT,
    )
    parser.add_argument("--dataset", choices=("mnist", "cifar10"), default=None)
    parser.add_argument("--latent-dim", type=int, default=32)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--variances",
        default=None,
        help="Comma-separated variances (default: preset's initial grid)",
    )
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--n-samples", type=int, default=256)
    parser.add_argument("--sample-seed", type=int, default=None)
    parser.add_argument("--data-root", default=str(DEFAULT_DATA_ROOT))
    parser.add_argument("--split-seed", type=int, default=SPLIT_SEED)
    parser.add_argument("--val-fraction", type=float, default=VAL_FRACTION)
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--max-val-samples", type=int, default=None)
    parser.add_argument("--max-test-samples", type=int, default=None)
    parser.add_argument(
        "--extractor-id",
        default=None,
        help="Extractor id (default: mnist_cnn_v1 or cifar10_inception_v3)",
    )
    parser.add_argument("--extractor-dir", default=None)
    parser.add_argument(
        "--inception-weights",
        default=None,
        help="Optional local InceptionV3 weights path for cifar10 prepare-extractor",
    )
    parser.add_argument("--extractor-epochs", type=int, default=10)
    parser.add_argument("--extractor-batch-size", type=int, default=128)
    parser.add_argument("--extractor-learning-rate", type=float, default=1e-3)
    parser.add_argument("--codec-dir", default=None)
    parser.add_argument("--codec-hidden-dims", default="256,128")
    parser.add_argument("--codec-epochs", type=int, default=10)
    parser.add_argument("--codec-batch-size", type=int, default=128)
    parser.add_argument("--codec-learning-rate", type=float, default=1e-3)
    parser.add_argument("--flow-epochs", type=int, default=10)
    parser.add_argument("--flow-max-steps", type=int, default=None)
    parser.add_argument("--flow-batch-size", type=int, default=128)
    parser.add_argument("--flow-hidden-dim", type=int, default=64)
    parser.add_argument("--flow-n-layers", type=int, default=4)
    parser.add_argument("--flow-learning-rate", type=float, default=1e-3)
    parser.add_argument("--flow-max-train-samples", type=int, default=None)
    parser.add_argument("--flow-max-val-samples", type=int, default=None)
    parser.add_argument("--noise-seed", type=int, default=None)
    parser.add_argument("--sample-batch-size", type=int, default=256)
    parser.add_argument("--png-max-images", type=int, default=16)
    parser.add_argument("--pr-k", type=int, default=3)
    parser.add_argument("--chunk-size", type=int, default=1024)
    parser.add_argument("--eval-batch-size", type=int, default=256)
    parser.add_argument("--output-root", default=str(DEFAULT_OUTPUT_ROOT))
    parser.add_argument("--logs-root", default=str(DEFAULT_LOGS_ROOT))
    parser.add_argument("--analysis-root", default=str(DEFAULT_ANALYSIS_ROOT))
    parser.add_argument("--report-tag", default=None)
    parser.add_argument("--job-tag", default=None)
    parser.add_argument("--worker", default=None)
    parser.add_argument("--device", default="auto")
    existing = parser.add_mutually_exclusive_group()
    existing.add_argument("--force", action="store_true")
    existing.add_argument("--skip-existing", action="store_true")
    parser.set_defaults(handler=_handle_run)

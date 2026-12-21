"""CLI command: orchestrate the MNIST/CIFAR-10 pilot and full presets."""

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
    PRESET_CIFAR10_FULL,
    PRESET_CIFAR10_PILOT,
    PRESET_MNIST_PILOT,
    run_cifar10_full,
    run_cifar10_pilot,
    run_mnist_full,
    run_mnist_pilot,
)
from image_generation.protocol import PRESET_MNIST_FULL


def _handle_run(args: argparse.Namespace) -> int:
    options = vars(args)
    preset = str(options["preset"])
    if preset in (PRESET_MNIST_FULL, PRESET_CIFAR10_FULL):
        dataset = "cifar10" if preset == PRESET_CIFAR10_FULL else "mnist"
        options["dataset"] = options.get("dataset") or dataset
        if options.get("epochs") is not None:
            for key in ("extractor_epochs", "codec_epochs", "flow_epochs"):
                options[key] = int(options["epochs"])
        result = (
            run_cifar10_full(options)
            if preset == PRESET_CIFAR10_FULL
            else run_mnist_full(options)
        )
        summary = result["summary"]
        status = "ok" if result["exit_code"] == 0 else "failed"
        if result.get("dry_run"):
            print(
                f"run {args.preset} status={status} dry_run=true "
                f"commands={len(summary.get('commands', []))}"
            )
            return int(result["exit_code"])
        print(
            f"run {args.preset} status={status} rows={len(summary['rows'])} "
            f"anomalies={len(summary['anomalies'])} "
            f"not_evaluable={len(summary.get('not_evaluable', []))} "
            f"report_dir={result['report_dir']}"
        )
        if result.get("test_summary") is not None:
            test_summary = result["test_summary"]
            print(
                f"run {preset} test status="
                f"{'ok' if not test_summary.get('anomalies') else 'failed'} "
                f"rows={len(test_summary['rows'])} "
                f"anomalies={len(test_summary['anomalies'])} "
                f"not_evaluable={len(test_summary.get('not_evaluable', []))}"
            )
        if result["stage_failures"]:
            for failure in result["stage_failures"]:
                print(
                    f"stage_failure stage={failure['stage']} "
                    f"label={failure['label']} exit_code={failure['exit_code']}"
                )
        return int(result["exit_code"])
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
            "Run a preset (extractor, codec, flows, samples, evaluation, "
            "summary) for mnist-pilot, cifar10-pilot, mnist-full or cifar10-full"
        ),
    )
    parser.add_argument(
        "--preset",
        choices=(
            PRESET_MNIST_PILOT,
            PRESET_CIFAR10_PILOT,
            PRESET_MNIST_FULL,
            PRESET_CIFAR10_FULL,
        ),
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
    parser.add_argument(
        "--dims",
        default=None,
        help="mnist-full: comma-separated latent dimensions (default: 16,32,64)",
    )
    parser.add_argument(
        "--seeds",
        default=None,
        help="mnist-full: comma-separated experiment seeds (default: 0,1,2)",
    )
    parser.add_argument(
        "--match-modes",
        default=None,
        help=(
            "mnist-full: comma-separated NID match modes "
            "(default: matched_energy,matched_variance)"
        ),
    )
    parser.add_argument(
        "--alphas",
        default=None,
        help="mnist-full: comma-separated denoising alphas (default: 0,0.25,0.5,1)",
    )
    parser.add_argument(
        "--geometry-k-values",
        default=None,
        help="mnist-full: override geometry k-list recorded in the protocol",
    )
    parser.add_argument(
        "--geometry-reference-k",
        type=int,
        default=None,
        help="mnist-full: override geometry reference_k recorded in the protocol",
    )
    parser.add_argument(
        "--geometry-dir",
        default=None,
        help=(
            "mnist-full: reuse one existing geometry run (single D/seed smoke "
            "or fixture runs only)"
        ),
    )
    parser.add_argument(
        "--pilot-summary",
        default=None,
        help="mnist-full: explicit pilot summary.json used for protocol locking",
    )
    parser.add_argument(
        "--evaluate-test",
        action="store_true",
        help=(
            "mnist-full: run the explicit final test-split sampling/evaluation "
            "stage after validation selection"
        ),
    )
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument(
        "--n-samples",
        type=int,
        default=None,
        help="Number of samples per configuration (pilot default 256; full 1024)",
    )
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
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help=("mnist-full: shorthand setting extractor, codec and flow epochs"),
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
    parser.add_argument(
        "--eval-memory-check",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "full presets: enable per-run training-memory diagnostics in evaluate "
            "(default: off for mnist-full, on for cifar10-full)"
        ),
    )
    parser.add_argument(
        "--memory-quantile",
        type=float,
        default=None,
        help="full presets: held-out quantile threshold for memory cases",
    )
    parser.add_argument(
        "--memory-max-cases",
        type=int,
        default=None,
        help="full presets: maximum reported memory cases per evaluation",
    )
    parser.add_argument(
        "--memory-train-samples",
        type=int,
        default=None,
        help="full presets: optional train-library subset for memory checks",
    )
    parser.add_argument(
        "--skip-summary",
        action="store_true",
        help="full presets: skip automatic read-only summary after the run",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="full presets: print planned commands without training or writing",
    )
    parser.add_argument(
        "--worker-index",
        type=int,
        default=None,
        help="mnist-full sharding index (default: env WORKER_INDEX or 0)",
    )
    parser.add_argument(
        "--num-workers",
        "--worker-count",
        dest="num_workers",
        type=int,
        default=None,
        help="mnist-full shard count (default: env WORKER_COUNT or 1)",
    )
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

"""CLI command: strictly read-only MNIST/CIFAR-10 summary and recommendation."""

from __future__ import annotations

import argparse
from pathlib import Path

from image_generation.artifacts import DEFAULT_ANALYSIS_ROOT, DEFAULT_OUTPUT_ROOT
from image_generation.experiments import default_report_tag, summarize_pilot
from image_generation.flows import normalize_dataset_name
from image_generation.full_summary import (
    default_full_report_tag,
    summarize_full,
)
from image_generation.protocol import PRESET_CIFAR10_FULL, PRESET_MNIST_FULL


def _handle_summary(args: argparse.Namespace) -> int:
    preset = getattr(args, "preset", "mnist-pilot")
    if preset in (PRESET_MNIST_FULL, PRESET_CIFAR10_FULL):
        dataset = "cifar10" if preset == PRESET_CIFAR10_FULL else "mnist"
        summary = summarize_full(
            Path(args.output_root),
            Path(args.analysis_root),
            dataset=dataset,
            protocol_path=args.protocol,
            split=str(args.split),
            report_tag=args.report_tag,
            png_max_images=int(args.png_max_images),
        )
        tag = args.report_tag or default_full_report_tag(
            summary.get("dataset", dataset), str(args.split)
        )
        report_dir = Path(args.analysis_root) / tag
        status = "ok" if not summary.get("anomalies") else "incomplete"
        print(
            f"summary {tag} preset={preset} status={status} "
            f"rows={len(summary['rows'])} anomalies={len(summary['anomalies'])} "
            f"not_evaluable={len(summary.get('not_evaluable', []))} "
            f"report_dir={report_dir}"
        )
        return 0
    dataset = normalize_dataset_name(args.dataset)
    summary = summarize_pilot(
        Path(args.output_root),
        Path(args.analysis_root),
        dataset=dataset,
        latent_dim=int(args.latent_dim),
        seed=int(args.seed),
        split=str(args.split),
        report_tag=args.report_tag,
        png_max_images=int(args.png_max_images),
    )
    tag = args.report_tag or default_report_tag(
        dataset, int(args.latent_dim), int(args.seed)
    )
    report_dir = Path(args.analysis_root) / tag
    print(
        f"summary {tag} status=ok rows={len(summary['rows'])} "
        f"anomalies={len(summary['anomalies'])} report_dir={report_dir}"
    )
    return 0


def register(subparsers: argparse._SubParsersAction) -> None:
    parser = subparsers.add_parser(
        "summary",
        help=(
            "Read-only summary of pilot or full outputs "
            "(no training, no output-tree writes)"
        ),
    )
    parser.add_argument(
        "--preset",
        choices=("mnist-pilot", PRESET_MNIST_FULL, PRESET_CIFAR10_FULL),
        default="mnist-pilot",
    )
    parser.add_argument("--dataset", choices=("mnist", "cifar10"), default="mnist")
    parser.add_argument("--latent-dim", type=int, default=32)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--protocol", default=None)
    parser.add_argument("--report-tag", default=None)
    parser.add_argument("--png-max-images", type=int, default=16)
    parser.add_argument("--output-root", default=str(DEFAULT_OUTPUT_ROOT))
    parser.add_argument("--analysis-root", default=str(DEFAULT_ANALYSIS_ROOT))
    parser.set_defaults(handler=_handle_summary)

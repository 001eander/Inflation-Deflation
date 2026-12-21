"""CLI command: strictly read-only research report and H1-H4 evaluation."""

from __future__ import annotations

import argparse
from pathlib import Path

from image_generation.artifacts import (
    DEFAULT_ANALYSIS_ROOT,
    DEFAULT_LOGS_ROOT,
    DEFAULT_OUTPUT_ROOT,
)
from image_generation.report import (
    ALL_DATASETS,
    generate_report,
    parse_report_datasets,
)


def _handle_report(args: argparse.Namespace) -> int:
    datasets = parse_report_datasets(args.datasets)
    report = generate_report(
        Path(args.output_root),
        Path(args.analysis_root),
        report_tag=args.report_tag,
        datasets=datasets,
        png_max_images=int(args.png_max_images),
        force=bool(args.force),
    )
    tag = report["report_tag"]
    report_dir = Path(args.analysis_root) / tag
    print(
        f"report {tag} status={report['status']} "
        f"datasets={','.join(report.get('dataset_selection', []))} "
        f"hypotheses={len(report.get('hypotheses', []))} "
        f"missing={len(report.get('missing', []))} "
        f"failed={len(report.get('failed', []))} "
        f"invalid={len(report.get('invalid', []))} "
        f"not_evaluable={len(report.get('not_evaluable', []))} "
        f"report_dir={report_dir}"
    )
    for entry in report.get("hypotheses", []):
        print(
            f"hypothesis dataset={entry.get('dataset')} split={entry.get('split')} "
            f"name={entry.get('hypothesis')} verdict={entry.get('verdict')}"
        )
    return 0


def register(subparsers: argparse._SubParsersAction) -> None:
    parser = subparsers.add_parser(
        "report",
        help=(
            "Read-only research report over synthetic diagnostics, MNIST and "
            "CIFAR-10 outputs with H1-H4 verdicts (never trains or modifies outputs)"
        ),
    )
    parser.add_argument("--output-root", default=str(DEFAULT_OUTPUT_ROOT))
    parser.add_argument("--analysis-root", default=str(DEFAULT_ANALYSIS_ROOT))
    parser.add_argument("--report-tag", default=None)
    parser.add_argument(
        "--datasets",
        default=",".join(ALL_DATASETS),
        help="comma-separated selection: mnist,cifar10,synthetic (or all)",
    )
    parser.add_argument("--logs-root", default=str(DEFAULT_LOGS_ROOT))
    parser.add_argument("--job-tag", default=None)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--png-max-images", type=int, default=16)
    parser.add_argument(
        "--force",
        action="store_true",
        help="clear and rewrite only this report tag directory under analysis_root",
    )
    parser.set_defaults(handler=_handle_report)


__all__ = ["register"]

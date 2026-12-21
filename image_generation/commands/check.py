"""CLI command: audit existing MNIST full runs against the locked protocol."""

from __future__ import annotations

import argparse
from pathlib import Path

from image_generation.artifacts import DEFAULT_OUTPUT_ROOT
from image_generation.audit import check_cifar10_full, check_mnist_full
from image_generation.common import atomic_write_json
from image_generation.protocol import PRESET_CIFAR10_FULL


def _handle_check(args: argparse.Namespace) -> int:
    preset = str(getattr(args, "preset", "mnist-full"))
    checker = check_cifar10_full if preset == PRESET_CIFAR10_FULL else check_mnist_full
    report = checker(
        Path(args.output_root),
        protocol_path=args.protocol,
        split=str(args.split),
        strict=bool(args.strict),
    )
    if args.report_path is not None:
        atomic_write_json(Path(args.report_path), report)
    print(
        f"check preset={preset} status={report['status']} ok={report['ok']} "
        f"not_evaluable={len(report['not_evaluable'])} "
        f"failed={len(report['failed'])} missing={len(report['missing'])} "
        f"invalid={len(report['invalid'])} "
        f"shared_id_violations={len(report['shared_id_violations'])} "
        f"problems={len(report['problems'])} strict={bool(args.strict)}"
    )
    for problem in report["problems"]:
        path = problem.get("path") or problem.get("run_dir") or ""
        print(
            f"problem kind={problem.get('kind')} stage={problem.get('stage')} "
            f"run_id={problem.get('run_id')} path={path} "
            f"reason={problem.get('reason', '')}"
        )
    for item in report["not_evaluable"]:
        print(
            f"not_evaluable kind={item.get('kind')} stage={item.get('stage')} "
            f"D={item.get('D', '')} seed={item.get('seed', '')} "
            f"group={item.get('group', '')} variance={item.get('variance', '')} "
            f"match_mode={item.get('match_mode', '')} alpha={item.get('alpha', '')} "
            f"run_id={item.get('run_id')} path={item.get('path', '')} "
            f"reason={item.get('reason', '')}"
        )
    return int(report["exit_code"])


def register(subparsers: argparse._SubParsersAction) -> None:
    parser = subparsers.add_parser(
        "check",
        help=(
            "Audit existing MNIST/CIFAR-10 full runs against the locked "
            "protocol and expected matrix (read-only; --strict fails on any issue)"
        ),
    )
    parser.add_argument(
        "--preset",
        choices=("mnist-full", PRESET_CIFAR10_FULL),
        default="mnist-full",
    )
    parser.add_argument("--dataset", choices=("mnist", "cifar10"), default="mnist")
    parser.add_argument("--output-root", default=str(DEFAULT_OUTPUT_ROOT))
    parser.add_argument("--protocol", default=None)
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--report-path", default=None)
    parser.add_argument("--strict", action="store_true")
    parser.set_defaults(handler=_handle_check)

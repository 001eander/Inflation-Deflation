"""Read-only audit of full-matrix outputs against the locked protocol."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .common import sha256_file
from .full_summary import collect_full_summary
from .protocol import (
    PRESET_CIFAR10_FULL,
    PRESET_MNIST_FULL,
    PROTOCOL_NAME,
    PROTOCOL_NAME_CIFAR10_FULL,
    ProtocolError,
    load_protocol,
    validate_protocol,
)


def _protocol_problem(
    kind: str, path: Path, reason: str, *, run_id: str
) -> dict[str, Any]:
    return {
        "kind": kind,
        "stage": "protocol",
        "run_id": run_id,
        "run_dir": str(path),
        "path": str(path),
        "reason": reason,
    }


def _sort_problems(problems: list[dict[str, Any]]) -> list[dict[str, Any]]:
    unique: dict[tuple[str, ...], dict[str, Any]] = {}
    for entry in problems:
        key = (
            str(entry.get("kind", "")),
            str(entry.get("stage", "")),
            str(entry.get("run_id", "")),
            str(entry.get("run_dir") or entry.get("path") or ""),
            str(entry.get("reason", "")),
        )
        unique.setdefault(key, entry)
    return [unique[key] for key in sorted(unique)]


def _extractor_weight_problems(
    output_root: Path, protocol: dict[str, Any], summary: dict[str, Any]
) -> list[dict[str, Any]]:
    problems: list[dict[str, Any]] = []
    from .artifacts import Layout

    layout = Layout(output_root)
    protocol_extractor = protocol.get("extractor") or {}
    overrides = (
        protocol.get("runtime_overrides")
        if isinstance(protocol.get("runtime_overrides"), dict)
        else {}
    )
    extractor_dir = (
        Path(str(overrides["extractor_dir"]))
        if overrides.get("extractor_dir")
        else layout.extractor_dir(str(protocol_extractor.get("id") or ""))
    )
    summary_extractor = summary.get("extractor") or {}
    candidates: list[tuple[str, str | None, str | None, str]] = []
    if summary_extractor.get("weights_path"):
        candidates.append(
            (
                str(summary_extractor.get("extractor_id") or "extractor"),
                str(summary_extractor.get("weights_path")),
                (
                    None
                    if summary_extractor.get("weights_sha256") is None
                    else str(summary_extractor.get("weights_sha256"))
                ),
                str(extractor_dir),
            )
        )
    if protocol_extractor.get("weights_path"):
        summary_weights_path = summary_extractor.get("weights_path")
        summary_is_override = bool(summary_extractor.get("external_override")) or (
            bool(summary_weights_path)
            and str(summary_extractor.get("extractor_id") or "")
            != str(protocol_extractor.get("id") or "")
        )
        same_path = summary_weights_path is not None and str(
            summary_weights_path
        ) == str(protocol_extractor.get("weights_path"))
        if not (summary_is_override and not same_path):
            candidates.append(
                (
                    str(protocol_extractor.get("id") or "extractor"),
                    str(protocol_extractor.get("weights_path")),
                    (
                        None
                        if protocol_extractor.get("weights_sha256") is None
                        else str(protocol_extractor.get("weights_sha256"))
                    ),
                    str(extractor_dir),
                )
            )
    seen: set[tuple[str, str]] = set()
    for run_id, weights_path, expected_sha256, run_dir in candidates:
        if not weights_path:
            continue
        marker = (run_id, weights_path)
        if marker in seen:
            continue
        seen.add(marker)
        path = Path(weights_path).expanduser()
        if not path.is_file():
            problems.append(
                {
                    "kind": "missing_weights",
                    "stage": "extractor",
                    "run_id": run_id,
                    "run_dir": run_dir,
                    "path": str(path),
                    "reason": f"missing extractor weights file: {path}",
                }
            )
            continue
        if expected_sha256:
            try:
                actual = sha256_file(path)
            except Exception as exc:  # noqa: BLE001 - corrupt/unreadable weights
                problems.append(
                    {
                        "kind": "invalid_weights",
                        "stage": "extractor",
                        "run_id": run_id,
                        "run_dir": run_dir,
                        "path": str(path),
                        "reason": f"failed to hash extractor weights: {exc}",
                    }
                )
                continue
            if actual != expected_sha256:
                problems.append(
                    {
                        "kind": "invalid_weights",
                        "stage": "extractor",
                        "run_id": run_id,
                        "run_dir": run_dir,
                        "path": str(path),
                        "reason": (
                            f"extractor weights sha256 mismatch at {path}: "
                            f"expected {expected_sha256}, got {actual}"
                        ),
                    }
                )
    return problems


def check_full(
    output_root: Path | str,
    *,
    protocol: dict[str, Any] | None = None,
    protocol_path: Path | str | None = None,
    split: str = "val",
    strict: bool = False,
    dataset: str | None = None,
) -> dict[str, Any]:
    """Audit existing runs against the locked protocol and expected matrix."""
    from .artifacts import Layout

    requested_dataset = str(dataset or "mnist").lower()
    if requested_dataset == "cifar-10":
        requested_dataset = "cifar10"
    protocol_name = (
        PROTOCOL_NAME_CIFAR10_FULL if requested_dataset == "cifar10" else PROTOCOL_NAME
    )
    layout = Layout(output_root)
    problems: list[dict[str, Any]] = []
    resolved_protocol: dict[str, Any] | None = None
    protocol_source: str | None = None
    protocol_present = True
    protocol_run_id = f"{protocol_name}_protocol"
    if protocol is not None:
        try:
            resolved_protocol = validate_protocol(protocol)
            protocol_source = "argument"
        except ProtocolError as exc:
            problems.append(
                _protocol_problem(
                    "corrupt_protocol",
                    Path("<argument>"),
                    str(exc),
                    run_id=protocol_run_id,
                )
            )
    elif protocol_path is not None:
        path = Path(protocol_path)
        protocol_present = path.is_file()
        if not protocol_present:
            problems.append(
                _protocol_problem(
                    "missing_protocol",
                    path,
                    f"missing protocol file: {path}",
                    run_id=protocol_run_id,
                )
            )
        else:
            try:
                resolved_protocol = load_protocol(path)
                protocol_source = str(path)
            except ProtocolError as exc:
                problems.append(
                    _protocol_problem(
                        "corrupt_protocol", path, str(exc), run_id=protocol_run_id
                    )
                )
    else:
        path = layout.protocol_path(protocol_name)
        protocol_present = path.is_file()
        if not protocol_present:
            problems.append(
                _protocol_problem(
                    "missing_protocol",
                    path,
                    f"missing locked protocol file: {path}",
                    run_id=protocol_run_id,
                )
            )
        else:
            try:
                resolved_protocol = load_protocol(path)
                protocol_source = str(path)
            except ProtocolError as exc:
                problems.append(
                    _protocol_problem(
                        "corrupt_protocol", path, str(exc), run_id=protocol_run_id
                    )
                )
    if resolved_protocol is None:
        problems_sorted = _sort_problems(problems)
        preset = (
            PRESET_CIFAR10_FULL if requested_dataset == "cifar10" else PRESET_MNIST_FULL
        )
        return {
            "schema_version": 1,
            "preset": preset,
            "dataset": requested_dataset,
            "split": str(split),
            "output_root": str(Path(output_root)),
            "protocol_path": None,
            "protocol_present": bool(protocol_present),
            "strict": bool(strict),
            "status": "failed",
            "ok": False,
            "clean": False,
            "problems": problems_sorted,
            "not_evaluable": [],
            "missing": [],
            "failed": [],
            "invalid": [
                item
                for item in problems_sorted
                if item.get("kind") in ("corrupt_protocol",)
            ],
            "shared_id_violations": [],
            "shared_id_checks": [],
            "runs": [],
            "status_summary": {"total": 0, "anomalies": len(problems_sorted)},
            "protocol": None,
            "exit_code": 1,
        }

    resolved_dataset = str(resolved_protocol.get("dataset") or requested_dataset)
    if resolved_dataset == "cifar-10":
        resolved_dataset = "cifar10"
    summary = collect_full_summary(
        output_root,
        protocol=resolved_protocol,
        split=split,
        dataset=resolved_dataset,
    )
    weight_problems = _extractor_weight_problems(
        Path(output_root), resolved_protocol, summary
    )
    problems = _sort_problems(
        problems + list(summary.get("anomalies", [])) + weight_problems
    )
    not_evaluable = list(summary.get("not_evaluable", []))
    missing = list(summary.get("missing", []))
    failed = list(summary.get("failed", []))
    invalid = list(summary.get("invalid", []))
    shared_violations = list(summary.get("shared_id_violations", []))
    # Refresh lists from the full problem set (they include protocol/weight issues).
    for problem in problems:
        kind = str(problem.get("kind", ""))
        if kind.startswith("missing_") and problem not in missing:
            missing.append(problem)
        if kind.startswith("failed_") and problem not in failed:
            failed.append(problem)
        if kind.startswith("invalid_") and problem not in invalid:
            invalid.append(problem)
    critical = bool(problems)
    if critical:
        if failed:
            status_label = "failed"
        elif missing:
            status_label = "incomplete"
        else:
            status_label = "invalid"
    elif not_evaluable:
        status_label = "not_evaluable"
    else:
        status_label = "ok"
    exit_code = 1 if critical or (strict and not_evaluable) else 0
    return {
        "schema_version": 1,
        "preset": str(
            resolved_protocol.get("preset")
            or (
                PRESET_CIFAR10_FULL
                if resolved_dataset == "cifar10"
                else PRESET_MNIST_FULL
            )
        ),
        "dataset": resolved_dataset,
        "split": str(split),
        "output_root": str(Path(output_root)),
        "protocol_path": protocol_source,
        "protocol_present": bool(protocol_present),
        "strict": bool(strict),
        "status": status_label,
        "ok": not critical,
        "clean": not critical and not not_evaluable,
        "problems": problems,
        "not_evaluable": not_evaluable,
        "missing": missing,
        "failed": failed,
        "invalid": invalid,
        "shared_id_violations": shared_violations,
        "shared_id_checks": list(summary.get("shared_id_checks", [])),
        "runs": list(summary.get("run_inventory", [])),
        "status_summary": dict(summary.get("status_summary", {})),
        "protocol": resolved_protocol,
        "memory": summary.get("memory"),
        "exit_code": int(exit_code),
    }


def check_mnist_full(
    output_root: Path | str,
    *,
    protocol: dict[str, Any] | None = None,
    protocol_path: Path | str | None = None,
    split: str = "val",
    strict: bool = False,
) -> dict[str, Any]:
    """Audit existing MNIST full runs against the locked protocol."""
    return check_full(
        output_root,
        protocol=protocol,
        protocol_path=protocol_path,
        split=split,
        strict=strict,
        dataset="mnist",
    )


def check_cifar10_full(
    output_root: Path | str,
    *,
    protocol: dict[str, Any] | None = None,
    protocol_path: Path | str | None = None,
    split: str = "val",
    strict: bool = False,
) -> dict[str, Any]:
    """Audit existing CIFAR-10 full runs against the locked protocol."""
    return check_full(
        output_root,
        protocol=protocol,
        protocol_path=protocol_path,
        split=split,
        strict=strict,
        dataset="cifar10",
    )


__all__ = ["check_cifar10_full", "check_full", "check_mnist_full"]

"""Read-only audit of MNIST full-matrix outputs against the locked protocol."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .full_summary import collect_mnist_full_summary
from .protocol import (
    PROTOCOL_NAME,
    ProtocolError,
    load_protocol,
    validate_protocol,
)


def _protocol_problem(kind: str, path: Path, reason: str) -> dict[str, Any]:
    return {
        "kind": kind,
        "stage": "protocol",
        "run_id": "mnist_full_protocol",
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


def check_mnist_full(
    output_root: Path | str,
    *,
    protocol: dict[str, Any] | None = None,
    protocol_path: Path | str | None = None,
    split: str = "val",
    strict: bool = False,
) -> dict[str, Any]:
    """Audit existing runs against the locked protocol and expected matrix."""
    from .artifacts import Layout

    layout = Layout(output_root)
    problems: list[dict[str, Any]] = []
    resolved_protocol: dict[str, Any] | None = None
    protocol_source: str | None = None
    protocol_present = True
    if protocol is not None:
        try:
            resolved_protocol = validate_protocol(protocol)
            protocol_source = "argument"
        except ProtocolError as exc:
            problems.append(
                _protocol_problem("corrupt_protocol", Path("<argument>"), str(exc))
            )
    elif protocol_path is not None:
        path = Path(protocol_path)
        protocol_present = path.is_file()
        if not protocol_present:
            problems.append(
                _protocol_problem(
                    "missing_protocol", path, f"missing protocol file: {path}"
                )
            )
        else:
            try:
                resolved_protocol = load_protocol(path)
                protocol_source = str(path)
            except ProtocolError as exc:
                problems.append(_protocol_problem("corrupt_protocol", path, str(exc)))
    else:
        path = layout.protocol_path(PROTOCOL_NAME)
        protocol_present = path.is_file()
        if not protocol_present:
            problems.append(
                _protocol_problem(
                    "missing_protocol",
                    path,
                    f"missing locked protocol file: {path}",
                )
            )
        else:
            try:
                resolved_protocol = load_protocol(path)
                protocol_source = str(path)
            except ProtocolError as exc:
                problems.append(_protocol_problem("corrupt_protocol", path, str(exc)))
    if resolved_protocol is None:
        problems_sorted = _sort_problems(problems)
        return {
            "schema_version": 1,
            "preset": "mnist-full",
            "dataset": "mnist",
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

    summary = collect_mnist_full_summary(
        output_root,
        protocol=resolved_protocol,
        split=split,
    )
    problems = _sort_problems(problems + list(summary.get("anomalies", [])))
    not_evaluable = list(summary.get("not_evaluable", []))
    missing = list(summary.get("missing", []))
    failed = list(summary.get("failed", []))
    invalid = list(summary.get("invalid", []))
    shared_violations = list(summary.get("shared_id_violations", []))
    # Refresh lists from the full problem set (they include protocol problems).
    for problem in problems:
        kind = str(problem.get("kind", ""))
        if kind.startswith("missing_") and problem not in missing:
            missing.append(problem)
        if kind.startswith("failed_") and problem not in failed:
            failed.append(problem)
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
        "preset": "mnist-full",
        "dataset": "mnist",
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
        "exit_code": int(exit_code),
    }


__all__ = ["check_mnist_full"]

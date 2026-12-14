#!/usr/bin/env python
"""Validate and summarise a main-batch manifest.

The manifest is the concatenation of the per-job manifests written by
scripts/run_main_batch.sh. This script checks that every run in the static run
list appears exactly once, then writes a Markdown summary with status counts,
wall time, KS per method and the list of failed runs.

Exit codes: 0 = every expected run is covered (failed runs are allowed and
reported), 1 = runs are missing or duplicated, 2 = unreadable input.
"""

import argparse
import csv
import datetime as dt
import statistics
import sys
from pathlib import Path

RUN_COLUMNS = (
    "run_id",
    "method",
    "dataset",
    "latent",
    "noise_type",
    "sig2",
    "seed",
    "array_index",
    "entrypoint",
    "chunk",
)


def parse_args():
    repo_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run-list",
        type=Path,
        default=repo_root / "scripts" / "runs" / "main_batch.tsv",
    )
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def read_run_list(path):
    rows = []
    with path.open(encoding="utf-8") as handle:
        for lineno, line in enumerate(handle, 1):
            line = line.rstrip("\n")
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            fields = line.split("\t")
            if len(fields) != len(RUN_COLUMNS):
                raise ValueError(
                    f"{path}:{lineno}: expected {len(RUN_COLUMNS)} tab-separated "
                    f"fields, got {len(fields)}"
                )
            rows.append(dict(zip(RUN_COLUMNS, fields)))
    return rows


def read_manifest(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def as_float(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def main():
    args = parse_args()
    expected_rows = read_run_list(args.run_list)
    expected = {row["run_id"]: row for row in expected_rows}
    manifest_rows = read_manifest(args.manifest)

    counts = {}
    duplicate_ids = []
    for row in manifest_rows:
        run_id = row.get("run_id", "")
        counts[run_id] = counts.get(run_id, 0) + 1
        if counts[run_id] == 2:
            duplicate_ids.append(run_id)
    missing = sorted(set(expected) - set(counts))
    unexpected = sorted(set(counts) - set(expected))

    status_counts = {}
    retries = []
    failed = []
    wall_total = 0.0
    wall_max = 0.0
    ks_by_method = {}
    for row in manifest_rows:
        status = row.get("status", "")
        status_counts[status] = status_counts.get(status, 0) + 1
        attempts = as_float(row.get("attempts")) or 0
        if attempts > 1:
            retries.append(row)
        if status == "failed":
            failed.append(row)
        wall = as_float(row.get("wall_seconds"))
        if wall is not None:
            wall_total += wall
            wall_max = max(wall_max, wall)
        ks = as_float(row.get("ks"))
        if ks is not None and status in ("ok", "skipped"):
            ks_by_method.setdefault(row.get("method", "?"), []).append((ks, row))

    lines = [
        "# Main batch manifest summary",
        "",
        f"- generated: {dt.datetime.now().astimezone().isoformat(timespec='seconds')}",
        f"- run list: `{args.run_list}`",
        f"- manifest: `{args.manifest}`",
        f"- expected runs: {len(expected)}",
        f"- manifest rows: {len(manifest_rows)}",
        f"- covered runs: {len(set(counts) & set(expected))}",
        "",
        "## Status",
        "",
        "| status | count |",
        "| --- | ---: |",
    ]
    for status in sorted(status_counts):
        lines.append(f"| {status} | {status_counts[status]} |")
    lines.extend(
        [
            "",
            f"- runs with more than one attempt: {len(retries)}",
            f"- wall time sum: {wall_total / 3600.0:.2f} h",
            f"- wall time max (per run): {wall_max:.0f} s",
            "",
            "## KS by method (ok/skipped runs)",
            "",
            "| method | n | min | median | max | min run (sigma^2) |",
            "| --- | ---: | ---: | ---: | ---: | --- |",
        ]
    )
    for method in sorted(ks_by_method):
        entries = ks_by_method[method]
        values = [value for value, _ in entries]
        _best_value, best_row = min(entries, key=lambda item: item[0])
        lines.append(
            f"| {method} | {len(values)} | {min(values):.6g} | "
            f"{statistics.median(values):.6g} | {max(values):.6g} | "
            f"{best_row.get('run_id', '?')} ({best_row.get('sig2', '?')}) |"
        )

    lines.extend(["", "## Failed runs", ""])
    if failed:
        lines.extend(
            [
                "| run_id | method | sigma^2 | attempts | host | GPU | run dir |",
                "| --- | --- | ---: | ---: | --- | --- | --- |",
            ]
        )
        for row in sorted(failed, key=lambda item: item.get("run_id", "")):
            lines.append(
                f"| {row.get('run_id', '?')} | {row.get('method', '?')} | "
                f"{row.get('sig2', '?')} | {row.get('attempts', '?')} | "
                f"{row.get('host', '?')} | {row.get('cuda_visible_devices', '?')} | "
                f"`{row.get('run_dir', '?')}` |"
            )
    else:
        lines.append("- none")

    if missing:
        lines.extend(["", "## Missing runs", ""])
        for run_id in missing:
            lines.append(f"- {run_id}")
    if duplicate_ids:
        lines.extend(["", "## Duplicated rows", ""])
        for run_id in sorted(set(duplicate_ids)):
            lines.append(f"- {run_id}")
    if unexpected:
        lines.extend(["", "## Unexpected run ids", ""])
        for run_id in unexpected:
            lines.append(f"- {run_id}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(
        f"expected={len(expected)} rows={len(manifest_rows)} "
        f"covered={len(set(counts) & set(expected))} failed={len(failed)} "
        f"missing={len(missing)} duplicates={len(set(duplicate_ids))} "
        f"unexpected={len(unexpected)}"
    )
    print(f"summary: {args.output}")

    if missing or duplicate_ids or unexpected:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

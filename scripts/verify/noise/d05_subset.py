"""Regenerate a representative subset of D05 banks with the archived run.py and
compare every field with the archived results/banks.csv.

No files in experiments/noise/ are modified. Outputs go to outputs/diagnostics/.
"""

import argparse
import csv
import importlib.util
import json
import platform
import sys
from pathlib import Path

import numpy as np
import scipy

ROOT = Path(__file__).resolve().parents[3]
RECORDS = ROOT / "experiments/noise/direction/02-normal-disagreement/records"
RESULTS = ROOT / "experiments/noise/direction/02-normal-disagreement/results"

# (split, size, bank, reason) — covers all four reference sizes and both splits.
BANKS = [
    ("calibration", 250, 0, "size 250 calibration first bank"),
    ("calibration", 500, 49, "size 500 calibration last bank"),
    ("test", 250, 50, "size 250 test first bank (sparse, severe errors)"),
    ("test", 500, 50, "size 500 test first bank (key anomaly setting)"),
    ("test", 1000, 50, "size 1000 test first bank"),
    ("test", 2000, 50, "size 2000 test first bank"),
]
INT_FIELDS = [
    "queries",
    "flags",
    "tp",
    "fp",
    "fn",
    "tn",
    "base_severe",
    "severe",
    "induced",
    "fixed",
    "improved",
]
FLOAT_FIELDS = ["mean_deg", "p99_deg"]
TOLERANCE = 1e-7


def load_runner():
    sys.path.insert(0, str(RECORDS))
    spec = importlib.util.spec_from_file_location("d05_run", RECORDS / "run.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def read_archive():
    rows = {}
    with (RESULTS / "banks.csv").open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            key = (
                row["split"],
                int(row["size"]),
                int(row["bank"]),
                row["method"],
                int(row["threshold"]),
            )
            if key in rows:
                raise ValueError(f"duplicate archived row {key}")
            rows[key] = row
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)

    runner = load_runner()
    protocol = runner.P
    archived = read_archive()
    total_banks = protocol["banks_per_size"]

    comparisons = []
    failures = []
    for split, size, bank, reason in BANKS:
        size_index = protocol["sizes"].index(size)
        job_id = size_index * total_banks + bank
        rows = runner.evaluate((split, size, bank, job_id))
        for row in rows:
            key = (
                row["split"],
                int(row["size"]),
                int(row["bank"]),
                row["method"],
                int(row["threshold"]),
            )
            if key not in archived:
                failures.append(f"missing archived row {key}")
                continue
            expected = archived[key]
            # Check identity fields shared with the archive.
            for field in ("ref_seed", "query_seed"):
                if int(expected[field]) != int(row[field]):
                    failures.append(f"{key} {field}: {row[field]} != {expected[field]}")
            field_rows = []
            for field in INT_FIELDS:
                archived_value = expected[field]
                new_value = row[field]
                if archived_value == "":
                    ok = new_value is None
                    diff = ""
                    new_repr = str(new_value)
                else:
                    ok = new_value is not None and int(archived_value) == int(new_value)
                    diff = (
                        abs(int(archived_value) - int(new_value))
                        if new_value is not None
                        else ""
                    )
                    new_repr = str(new_value)
                field_rows.append(
                    (
                        field,
                        str(archived_value),
                        new_repr,
                        "" if ok else "mismatch",
                        diff,
                    )
                )
                if not ok:
                    failures.append(
                        f"{key} {field}: archived={archived_value!r} new={new_value!r}"
                    )
            for field in FLOAT_FIELDS:
                archived_value = float(expected[field])
                new_value = float(row[field])
                diff = abs(archived_value - new_value)
                ok = diff <= TOLERANCE
                field_rows.append(
                    (
                        field,
                        expected[field],
                        repr(new_value),
                        "ok" if ok else "mismatch",
                        diff,
                    )
                )
                comparisons.append(
                    {
                        "split": split,
                        "size": size,
                        "bank": bank,
                        "job_id": job_id,
                        "reason": reason,
                        "method": row["method"],
                        "threshold": row["threshold"],
                        "field": field,
                        "archived": expected[field],
                        "recomputed": repr(new_value),
                        "absdiff": diff,
                        "status": "ok" if ok else "mismatch",
                    }
                )
                if not ok:
                    failures.append(
                        f"{key} {field}: archived={archived_value!r} new={new_value!r} diff={diff}"
                    )
            for field, archived_value, new_value, status, diff in field_rows:
                if field in FLOAT_FIELDS:
                    continue
                comparisons.append(
                    {
                        "split": split,
                        "size": size,
                        "bank": bank,
                        "job_id": job_id,
                        "reason": reason,
                        "method": row["method"],
                        "threshold": row["threshold"],
                        "field": field,
                        "archived": archived_value,
                        "recomputed": new_value,
                        "absdiff": diff,
                        "status": status,
                    }
                )
        print(
            f"{split:12s} size={size:4d} bank={bank:3d} job_id={job_id:3d} rows={len(rows):2d} ok",
            flush=True,
        )

    csv_path = out / "subset_comparison.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as stream:
        fields = [
            "split",
            "size",
            "bank",
            "job_id",
            "reason",
            "method",
            "threshold",
            "field",
            "archived",
            "recomputed",
            "absdiff",
            "status",
        ]
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(comparisons)
    manifest = {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "banks": [
            {
                "split": split,
                "size": size,
                "bank": bank,
                "job_id": protocol["sizes"].index(size) * total_banks + bank,
                "reason": reason,
            }
            for split, size, bank, reason in BANKS
        ],
        "rows_compared": len(comparisons),
        "max_float_absdiff": max(
            (float(r["absdiff"]) for r in comparisons if r["field"] in FLOAT_FIELDS),
            default=0.0,
        ),
        "failures": failures,
    }
    (out / "subset_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(
        f"compared {len(comparisons)} fields across {len(BANKS)} banks; "
        f"max float absdiff={manifest['max_float_absdiff']:.3g}; "
        f"failures={len(failures)}",
        flush=True,
    )
    if failures:
        for failure in failures[:20]:
            print("FAIL:", failure, flush=True)
        raise SystemExit(1)
    print("D05 representative subset reproduction passed", flush=True)


if __name__ == "__main__":
    main()

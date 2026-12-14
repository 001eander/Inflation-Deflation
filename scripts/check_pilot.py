#!/usr/bin/env python
"""Validate the three pilot anchor runs without retraining anything.

Checks, for every row of the pilot run list:
  * config.txt, checkpoint_best.pt, KS_final.npy, density_flow.npy exist;
  * config.txt records a CUDA device (the official entry silently falls back to CPU);
  * KS_final.npy is finite and below 0.5;
  * KS is in the expected decade (1e-3 for NID, 1e-2 for IID/FOM);
  * density_flow.npy is finite and has the official KS grid shape (500, 500);
  * wall time is recorded in walltime.txt (preferred) or the job manifest;
  * wall time above 3600s is reported as a warning.

Exit codes: 0 = pass, 2 = pass with warnings, 1 = hard failure.
"""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

KS_GRID = 500  # official calculate_KS_stats(..., precision=500), sphere multiplier=1
# Paper Fig. 5 row 2 (sphere/correlated): NID 0.00231, IID 0.01257, FOM 0.01127.
EXPECTED_KS = {"nid": 1e-3, "iid": 1e-2, "fom": 1e-2}
COLUMNS = (
    "run_id",
    "method",
    "dataset",
    "latent",
    "noise_type",
    "sig2",
    "seed",
    "array_index",
    "entrypoint",
)
MAX_ANCHOR_KS = 0.5
WALL_WARN_SECONDS = 3600.0


def parse_args():
    repo_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run-list",
        type=Path,
        default=repo_root / "scripts" / "runs" / "pilot.tsv",
        help="tab-separated run list",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=repo_root / "outputs" / "sphere_correlated",
        help="root passed to the official entries as --output_dir",
    )
    parser.add_argument(
        "--logs-dir",
        type=Path,
        default=repo_root / "logs" / "jobs",
        help="directory holding the per-job log directories and manifests",
    )
    parser.add_argument(
        "--job-tag",
        default=None,
        help="job tag, e.g. pilot_anchor_12345; default is the newest manifest",
    )
    return parser.parse_args()


def read_run_list(path):
    rows = []
    with path.open(encoding="utf-8") as handle:
        for lineno, line in enumerate(handle, 1):
            line = line.rstrip("\n")
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            fields = line.split("\t")
            if len(fields) != len(COLUMNS):
                raise ValueError(
                    f"{path}:{lineno}: expected {len(COLUMNS)} tab-separated "
                    f"fields, got {len(fields)}"
                )
            rows.append(dict(zip(COLUMNS, fields)))
    return rows


def read_manifest(path):
    if path is None or not path.is_file():
        return {}
    with path.open(encoding="utf-8", newline="") as handle:
        return {row["run_id"]: row for row in csv.DictReader(handle, delimiter="\t")}


def find_newest_manifest(logs_dir):
    manifests = sorted(
        logs_dir.glob("pilot_*/manifest.tsv"), key=lambda p: p.stat().st_mtime
    )
    return manifests[-1] if manifests else None


def read_walltime(run_dir):
    path = run_dir / "walltime.txt"
    if not path.is_file():
        return {}
    values = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        key, sep, value = line.partition("=")
        if sep:
            values[key.strip()] = value.strip()
    return values


def load_scalar(path):
    return float(np.asarray(np.load(path)).item())


def check_run(row, output_root, manifest):
    run_dir = (
        output_root
        / row["dataset"]
        / row["latent"]
        / row["noise_type"]
        / f"sig2_{row['sig2']}_seed_{row['seed']}"
    )
    result = {
        "run_id": row["run_id"],
        "method": row["method"],
        "run_dir": run_dir,
        "failures": [],
        "warnings": [],
        "ks": None,
        "shape": None,
        "wall_seconds": None,
    }

    required = ("config.txt", "checkpoint_best.pt", "KS_final.npy", "density_flow.npy")
    for name in required:
        path = run_dir / name
        if not path.is_file() or path.stat().st_size == 0:
            result["failures"].append(f"missing {name}")

    config_path = run_dir / "config.txt"
    if config_path.is_file():
        config_text = config_path.read_text(encoding="utf-8", errors="replace")
        if "device(type='cuda'" not in config_text:
            result["failures"].append(
                "config.txt does not record a CUDA device (silent CPU fallback?)"
            )

    ks_path = run_dir / "KS_final.npy"
    if ks_path.is_file():
        try:
            result["ks"] = load_scalar(ks_path)
        except Exception as exc:  # noqa: BLE001 - report the actual load failure
            result["failures"].append(f"KS_final.npy unreadable: {exc}")
        if result["ks"] is not None:
            if not np.isfinite(result["ks"]):
                result["failures"].append(f"KS is not finite: {result['ks']}")
            elif result["ks"] >= MAX_ANCHOR_KS:
                result["failures"].append(
                    f"KS {result['ks']:.6g} >= {MAX_ANCHOR_KS} (anchor anomaly)"
                )
            else:
                expected = EXPECTED_KS.get(row["method"])
                if expected is not None:
                    low, high = expected / 10.0, expected * 10.0
                    if not low <= result["ks"] < high:
                        result["failures"].append(
                            f"KS {result['ks']:.6g} outside expected "
                            f"[{low:.0e}, {high:.0e}) for {row['method']}"
                        )

    density_path = run_dir / "density_flow.npy"
    if density_path.is_file():
        try:
            density = np.load(density_path)
        except Exception as exc:  # noqa: BLE001
            result["failures"].append(f"density_flow.npy unreadable: {exc}")
        else:
            result["shape"] = tuple(density.shape)
            if result["shape"] != (KS_GRID, KS_GRID):
                result["failures"].append(
                    f"density shape {result['shape']} != ({KS_GRID}, {KS_GRID})"
                )
            if not np.all(np.isfinite(density)):
                result["failures"].append("density_flow.npy contains NaN/Inf")

    walltime = read_walltime(run_dir)
    wall = walltime.get("wall_seconds")
    if wall is None and row["run_id"] in manifest:
        wall = manifest[row["run_id"]].get("wall_seconds")
    if wall is not None:
        try:
            result["wall_seconds"] = float(wall)
        except ValueError:
            result["failures"].append(f"unparseable wall_seconds: {wall}")
        else:
            if result["wall_seconds"] > WALL_WARN_SECONDS:
                result["warnings"].append(
                    f"wall time {result['wall_seconds']:.0f}s exceeds "
                    f"{WALL_WARN_SECONDS:.0f}s"
                )
    else:
        result["failures"].append("wall time not recorded")

    recorded_status = walltime.get("status")
    if recorded_status in ("failed", "incomplete"):
        result["failures"].append(f"worker recorded status={recorded_status}")
    elif recorded_status and recorded_status not in ("ok", "skipped"):
        result["warnings"].append(f"worker recorded status={recorded_status}")

    return result


def main():
    args = parse_args()
    rows = read_run_list(args.run_list)

    manifest_path = (
        args.logs_dir / args.job_tag / "manifest.tsv"
        if args.job_tag
        else find_newest_manifest(args.logs_dir)
    )
    manifest = read_manifest(manifest_path)

    print(f"run list : {args.run_list}")
    print(f"results  : {args.output_root}")
    print(f"manifest : {manifest_path if manifest_path else '<not found>'}")
    print()
    header = f"{'run_id':<24} {'method':<6} {'KS':>12} {'density':>12} {'wall(s)':>8}  status"
    print(header)
    print("-" * len(header))

    hard_failures = 0
    warnings = 0
    wall_times = []
    for row in rows:
        result = check_run(row, args.output_root, manifest)
        if result["wall_seconds"] is not None:
            wall_times.append(result["wall_seconds"])

        if result["failures"]:
            status = "FAIL"
            hard_failures += 1
        elif result["warnings"]:
            status = "WARN"
            warnings += 1
        else:
            status = "PASS"

        ks_text = "n/a" if result["ks"] is None else f"{result['ks']:.6g}"
        shape_text = "n/a" if result["shape"] is None else str(result["shape"])
        wall_text = (
            "n/a" if result["wall_seconds"] is None else f"{result['wall_seconds']:.0f}"
        )
        print(
            f"{result['run_id']:<24} {result['method']:<6} {ks_text:>12} "
            f"{shape_text:>12} {wall_text:>8}  {status}"
        )
        for failure in result["failures"]:
            print(f"    FAIL: {failure}")
        for warning in result["warnings"]:
            print(f"    WARN: {warning}")

    print()
    if wall_times:
        print(
            f"wall time: min={min(wall_times):.0f}s max={max(wall_times):.0f}s "
            f"(pilot job wall time is the max over parallel workers)"
        )
    if hard_failures:
        print(f"OVERALL: FAIL ({hard_failures} run(s), {warnings} warning(s))")
        return 1
    if warnings:
        print(f"OVERALL: PASS WITH WARNINGS ({warnings} warning(s))")
        return 2
    print("OVERALL: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())

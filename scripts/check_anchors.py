#!/usr/bin/env python
"""Check the three pilot anchors before submitting main-batch jobs.

An anchor is reported as failed when one of config.txt, checkpoint_best.pt,
KS_final.npy or density_flow.npy is missing/empty, when KS is not finite, when
density_flow.npy contains NaN/Inf, or when config.txt does not record a CUDA
device. The sigma^2 = 1e-3 anchors (NID and IID) are additionally anomalous when
KS >= --ks-max (default 0.5), the "obviously wrong" threshold from the spec.

Exit codes: 0 = pass, 1 = anomaly, 2 = result tree cannot be inspected.
"""

import argparse
import datetime as dt
import socket
import sys
from pathlib import Path

import numpy as np

ANCHORS = (
    {
        "name": "NID@1e-3",
        "method": "nid",
        "noise_type": "normal",
        "sig2": "0.001",
        "apply_ks_max": True,
    },
    {
        "name": "IID@1e-3",
        "method": "iid",
        "noise_type": "gaussian",
        "sig2": "0.001",
        "apply_ks_max": True,
    },
    {
        "name": "FOM",
        "method": "fom",
        "noise_type": "FOM",
        "sig2": "0.0",
        "apply_ks_max": False,
    },
)
SEED = "2"
REQUIRED = ("config.txt", "checkpoint_best.pt", "KS_final.npy", "density_flow.npy")


def parse_args():
    repo_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-root",
        type=Path,
        default=repo_root / "outputs" / "sphere_correlated",
        help="root passed to the official entries as --output_dir",
    )
    parser.add_argument(
        "--ks-max",
        type=float,
        default=0.5,
        help="KS threshold for the sigma^2=1e-3 anchors (default: 0.5)",
    )
    parser.add_argument(
        "--diagnosis",
        type=Path,
        default=None,
        help="write a Markdown diagnosis here when an anomaly is found",
    )
    return parser.parse_args()


def anchor_dir(output_root, anchor):
    return (
        output_root
        / "sphere"
        / "correlated"
        / anchor["noise_type"]
        / f"sig2_{anchor['sig2']}_seed_{SEED}"
    )


def inspect(output_root, anchor, ks_max):
    run_dir = anchor_dir(output_root, anchor)
    reasons = []
    values = {"run_dir": run_dir, "ks": None, "density_shape": None}

    if not run_dir.is_dir():
        reasons.append("run directory is missing")
        return values, reasons

    for name in REQUIRED:
        path = run_dir / name
        if not path.is_file() or path.stat().st_size == 0:
            reasons.append(f"missing or empty {name}")

    config_path = run_dir / "config.txt"
    if config_path.is_file():
        config_text = config_path.read_text(encoding="utf-8", errors="replace")
        if "device(type='cuda'" not in config_text:
            reasons.append("config.txt does not record a CUDA device")

    ks_path = run_dir / "KS_final.npy"
    if ks_path.is_file():
        try:
            values["ks"] = float(np.asarray(np.load(ks_path)).reshape(-1)[0])
        except Exception as exc:  # noqa: BLE001 - report the actual load failure
            reasons.append(f"KS_final.npy unreadable: {exc}")
        else:
            if not np.isfinite(values["ks"]):
                reasons.append(f"KS is not finite: {values['ks']}")
            elif anchor["apply_ks_max"] and values["ks"] >= ks_max:
                reasons.append(f"KS {values['ks']:.6g} >= {ks_max:g} (anchor anomaly)")

    density_path = run_dir / "density_flow.npy"
    if density_path.is_file():
        try:
            density = np.load(density_path)
        except Exception as exc:  # noqa: BLE001
            reasons.append(f"density_flow.npy unreadable: {exc}")
        else:
            values["density_shape"] = tuple(density.shape)
            if not np.all(np.isfinite(density)):
                reasons.append("density_flow.npy contains NaN/Inf")

    return values, reasons


def write_diagnosis(path, output_root, ks_max, results):
    lines = [
        "# Main batch anchor diagnosis",
        "",
        f"- time: {dt.datetime.now().astimezone().isoformat(timespec='seconds')}",
        f"- host: {socket.gethostname()}",
        f"- output root: `{output_root}`",
        f"- KS threshold for sigma^2=1e-3 anchors: {ks_max:g}",
        (
            "- action: main-batch submission paused; no new chunk is submitted "
            "until the cause is resolved."
        ),
        "",
        "| anchor | run dir | KS | density shape | verdict |",
        "| --- | --- | ---: | --- | --- |",
    ]
    for name, values, reasons in results:
        ks_text = "n/a" if values["ks"] is None else f"{values['ks']:.6g}"
        shape_text = (
            "n/a" if values["density_shape"] is None else str(values["density_shape"])
        )
        verdict = "PASS" if not reasons else "ANOMALY"
        lines.append(
            f"| {name} | `{values['run_dir']}` | {ks_text} | {shape_text} | {verdict} |"
        )
    lines.append("")
    lines.append("## Reasons")
    lines.append("")
    anomalies = [(name, reasons) for name, _, reasons in results if reasons]
    if not anomalies:
        lines.append("- none")
    for name, reasons in anomalies:
        for reason in reasons:
            lines.append(f"- {name}: {reason}")
    lines.append("")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def main():
    args = parse_args()
    if not args.output_root.is_dir():
        print(f"output root not found: {args.output_root}", file=sys.stderr)
        return 2

    results = []
    anomalies = 0
    header = f"{'anchor':<10} {'KS':>12} {'density':>12}  status"
    print(f"output root: {args.output_root}")
    print(header)
    print("-" * len(header))
    for anchor in ANCHORS:
        values, reasons = inspect(args.output_root, anchor, args.ks_max)
        results.append((anchor["name"], values, reasons))
        if reasons:
            anomalies += 1
        ks_text = "n/a" if values["ks"] is None else f"{values['ks']:.6g}"
        shape_text = (
            "n/a" if values["density_shape"] is None else str(values["density_shape"])
        )
        status = "PASS" if not reasons else "ANOMALY"
        print(f"{anchor['name']:<10} {ks_text:>12} {shape_text:>12}  {status}")
        for reason in reasons:
            print(f"    ANOMALY: {reason}")

    if anomalies:
        if args.diagnosis is not None:
            write_diagnosis(args.diagnosis, args.output_root, args.ks_max, results)
            print(f"diagnosis written to {args.diagnosis}")
        print(f"OVERALL: ANOMALY ({anomalies} anchor(s))")
        return 1
    print("OVERALL: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())

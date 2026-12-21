"""Bank-level, paired, size-stratified bootstrap of held-out D05 results."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


def read(o, name):
    return json.loads((o / name).read_text(encoding="utf-8"))


def analyze(o):
    m = read(o, "manifest.json")
    for name, sha in m["files"].items():
        if hashlib.sha256((o / name).read_bytes()).hexdigest() != sha:
            raise ValueError(name)
    p = read(o, "protocol.json")
    selected = read(o, "selection.json")["selected_deg"]
    rng = np.random.default_rng(7100000)
    b = 2000
    n = p["banks_per_size"] - p["calibration_banks_per_size"]
    with (o / "test.csv").open(encoding="utf-8", newline="") as stream:
        table = list(csv.DictReader(stream))
    # A row of draws resamples n whole banks within each size. Share draws across
    # detectors, reference methods, thresholds and contrast endpoints.
    draws = [rng.integers(n, size=(b, n)) for _ in p["sizes"]]
    results = []
    win_rows = []
    for t in dict.fromkeys((selected, p["baseline_deg"])):
        by_size = {}
        for j, size in enumerate(p["sizes"]):
            data = [
                x
                for x in table
                if int(x["size"]) == size and int(x["threshold"]) in (0, t)
            ]
            series = {}
            for method in ("k20", "k12", "k8", "adaptive", "angle", "distance"):
                series[method] = sorted(
                    (x for x in data if x["method"] == method),
                    key=lambda x: int(x["bank"]),
                )
                assert len(series[method]) == n
                assert [r["ref_seed"] for r in series[method]] == [
                    r["ref_seed"] for r in series["k20"]
                ]
            for method in ("distance", "k20", "k12", "k8", "adaptive"):
                for metric in (
                    ("tp", "severe", "mean_deg")
                    if method == "distance"
                    else ("severe", "mean_deg")
                ):
                    d = np.array(
                        [
                            float(a[metric]) - float(c[metric])
                            for a, c in zip(series["angle"], series[method])
                        ]
                    )
                    if metric != "tp":
                        d *= -1
                    win_rows.append(
                        {
                            "size": size,
                            "threshold": t,
                            "comparator": method,
                            "metric": metric,
                            "angle_better": int(sum(d > 1e-10)),
                            "tied": int(sum(abs(d) <= 1e-10)),
                            "angle_worse": int(sum(d < -1e-10)),
                        }
                    )
            by_size[size] = {}
            for method, values in series.items():
                for key in ["severe", "mean_deg", "queries", "base_severe"] + (
                    ["flags", "tp", "fp"] if method in ("angle", "distance") else []
                ):
                    x = np.array([float(a[key]) for a in values])
                    by_size[size][method, key] = np.r_[x.sum(), x[draws[j]].sum(axis=1)]
        by_size[0] = {
            key: sum(v[key] for v in by_size.values()) for key in by_size[p["sizes"][0]]
        }
        for size, data in by_size.items():

            def metric(name, x, size=size, t=t):
                valid = np.isfinite(x[1:])
                if not np.isfinite(x[0]):
                    return
                lo, hi = np.percentile(x[1:][valid], [2.5, 97.5])
                results.append(
                    {
                        "size": size,
                        "threshold": t,
                        "metric": name,
                        "point": x[0],
                        "lower95": lo,
                        "upper95": hi,
                        "usable": valid.sum(),
                    }
                )

            banks = n if size else len(p["sizes"]) * n
            original = data["k20", "base_severe"]
            queries = data["k20", "queries"]
            with np.errstate(divide="ignore", invalid="ignore"):
                for method in ("angle", "distance"):
                    metric(method + "_recall_pct", 100 * data[method, "tp"] / original)
                    metric(
                        method + "_precision_pct",
                        100 * data[method, "tp"] / data[method, "flags"],
                    )
                    metric(
                        method + "_fpr_pct",
                        100 * data[method, "fp"] / (queries - original),
                    )
                metric(
                    "angle_minus_distance_recall_pp",
                    100 * (data["angle", "tp"] - data["distance", "tp"]) / original,
                )
                for c in ("distance", "adaptive", "k8", "k12", "k20"):
                    metric(
                        "angle_minus_" + c + "_severe_per_10000",
                        10000 * (data["angle", "severe"] - data[c, "severe"]) / queries,
                    )
                    metric(
                        "angle_minus_" + c + "_mean_deg",
                        (data["angle", "mean_deg"] - data[c, "mean_deg"]) / banks,
                    )
    for name, rows in (("intervals.csv", results), ("bank_comparisons.csv", win_rows)):
        with (o / name).open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
        print(name, len(rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    analyze(parser.parse_args().out)

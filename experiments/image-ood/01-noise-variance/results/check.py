"""Verify I01 using only the archived CSV and JSON files (Python 3.10+)."""

import csv
import itertools
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parents[1]


def load(name):
    with (ROOT / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def check(ok, where):
    if not ok:
        raise ValueError(f"I01 check failed: {where}")


def unique(path, key):
    rows = load(path)
    index = {key(row): row for row in rows}
    check(len(index) == len(rows), f"duplicate key in {path}")
    return index


def close(actual, expected, where):
    check(math.isclose(float(actual), expected, abs_tol=1e-12, rel_tol=0), where)


def group(r):
    return r["dataset"], r["noise"], float(r["variance"])


def main():
    protocol = json.loads((ROOT / "records/protocol.json").read_text(encoding="utf-8"))
    seeds = protocol["training_seeds"]
    design = {
        (ds, noise, v)
        for ds, spec in protocol["noise"].items()
        for noise, levels in spec.items()
        for v in levels
    }
    check(seeds == [0, 1, 2] and len(design) == 9, "design")
    runs = unique("results/runs.csv", lambda r: r["run"])
    manifest = unique("records/manifest.csv", lambda r: r["run"])
    archives = unique("records/archives.csv", lambda r: r["source"])
    check(len(runs) == 27 and runs.keys() == manifest.keys(), "27 run IDs")
    counts = Counter(r["source"] for r in runs.values())
    check(counts == {k: int(v["runs"]) for k, v in archives.items()}, "archive counts")
    epochs = unique("records/training.csv", lambda r: (r["run"], int(r["epoch"])))
    check(len(epochs) == 540, "epoch count")
    classes = unique("results/classes.csv", lambda r: (r["run"], r["negative"]))
    check(len(classes) == 243, "class count")
    changes = unique("results/class_changes.csv", lambda r: (*group(r), r["negative"]))
    check(len(changes) == 81, "class contrasts")
    conditions = unique("results/conditions.csv", group)
    check(set(conditions) == design, "condition IDs")
    splits = defaultdict(set)
    by_key = {}
    negatives = {
        "cifar10": [
            "airplane",
            "bird",
            "cat",
            "deer",
            "dog",
            "frog",
            "horse",
            "ship",
            "truck",
        ],
        "svhn": list("023456789"),
    }
    for name, r in runs.items():
        ds, noise, v = group(r)
        record = manifest[name]
        splits[ds].add(record["split_sha256"])
        check(record["status"] == "ok" and record["exit_code"] == "0", name)
        check(record["source"] == r["source"] and r["id_class"] == "1", name)
        check(r["epochs"] == record["epochs"] == "20", name)
        check(
            int(record["updates"]) == math.ceil(int(record["n_train"]) / 100) * 20, name
        )
        losses = [float(epochs[name, i]["val_nll_per_dim"]) for i in range(1, 21)]
        check(all(map(math.isfinite, losses)), name)
        close(r["val_nll"], min(losses), name)
        check(
            str(losses.index(min(losses)) + 1)
            == record["selected_epoch"]
            == r["best_epoch"],
            name,
        )
        vals = [float(classes[name, k]["auroc"]) for k in negatives[ds]]
        check(all(0 <= x <= 1 for x in vals), name)
        close(r["macro"], mean(vals), name)
        by_key[ds, noise, v, int(r["seed"])] = r
    check(all(len(s) == 1 for s in splits.values()), "split hashes")
    check(set(by_key) == {(*g, s) for g in design for s in seeds}, "paired design")
    for g, table in conditions.items():
        ds = g[0]
        models = [by_key[(*g, s)] for s in seeds]
        bases = [by_key[ds, "none", 0, s] for s in seeds]
        for model, base in zip(models, bases):
            for k in ("macro", "val_nll"):
                close(
                    model["delta_" + k], float(model[k]) - float(base[k]), model["run"]
                )
        for k in ("macro", "pooled", "val_nll", "delta_macro", "delta_val_nll"):
            values = [float(r[k]) for r in models]
            close(table[k + "_mean"], mean(values), g)
            close(table[k + "_sd"], stdev(values), g)
            for s in seeds:
                close(table[f"{k}_s{s}"], values[s], g)
        close(
            table["seeds_macro_up"], sum(float(r["delta_macro"]) > 0 for r in models), g
        )
        close(
            table["seeds_nll_down"],
            sum(float(r["delta_val_nll"]) < 0 for r in models),
            g,
        )
        for label in negatives[ds]:
            summary = changes[(*g, label)]
            diffs = []
            for s in seeds:
                a = classes[models[s]["run"], label]
                b = classes[bases[s]["run"], label]
                diff = float(a["auroc"]) - float(b["auroc"])
                close(a["delta_vs_none"], diff, g)
                close(summary[f"s{s}"], diff, g)
                diffs.append(diff)
            close(summary["delta_mean"], mean(diffs), g)
            close(summary["delta_sd"], stdev(diffs), g)
            close(summary["improved"], sum(x > 0 for x in diffs), g)
    contrasts = unique(
        "results/gaussian_minus_uniform.csv", lambda r: (r["dataset"], r["metric"])
    )
    check(len(contrasts) == 4, "noise contrasts")
    for ds in negatives:
        for k in ("macro", "val_nll"):
            row = contrasts[ds, k]
            diffs = []
            for s in seeds:
                gauss = float(by_key[ds, "gaussian", 0.1, s][k])
                diff = gauss - float(by_key[ds, "uniform", 0.1, s][k])
                close(row[f"s{s}"], diff, ds)
                diffs.append(diff)
            close(row["gaussian_minus_uniform"], mean(diffs), ds)
            close(row["sd"], stdev(diffs), ds)
    for s in seeds:
        series = [by_key["cifar10", "gaussian", v, s] for v in (0.1, 1, 10, 100)]
        macro = [float(by_key["cifar10", "none", 0, s]["macro"])] + [
            float(r["macro"]) for r in series
        ]
        check(all(a > b for a, b in itertools.pairwise(macro)), ("macro", s))
        for label in negatives["cifar10"]:
            scores = [float(classes[r["run"], label]["auroc"]) for r in series]
            check(all(a > b for a, b in itertools.pairwise(scores)), (label, s))
    print("I01 OK: 27 runs, 540 epochs, 243 class comparisons, 9 paired conditions.")


if __name__ == "__main__":
    main()

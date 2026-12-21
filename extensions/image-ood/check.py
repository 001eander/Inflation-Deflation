"""Offline checks for the three image reports. Run with Python >= 3.10."""

import csv
import math
import runpy
from collections import Counter
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parent
FIRST = ROOT / "01-noise-variance"
GRID = ROOT / "02-gaussian-grid"
FLOW = ROOT / "03-mflow"
SEEDS = range(3)
DATA = ("cifar10", "svhn")
LABELS = "023456789"
VAR = (0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50, 100)


def require(ok, where):
    if not ok:
        raise ValueError(f"Invalid archive: {where}")


def same(x, y):
    require(math.isclose(float(x), float(y), rel_tol=0, abs_tol=1e-12), (x, y))


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def index(path, key):
    rows = read(path)
    table = {key(r): r for r in rows}
    require(len(rows) == len(table), path)
    return table


def condition(row):
    return row["dataset"], row["noise"], float(row["variance"])


def grid():
    results = GRID / "results"
    prior = index(FIRST / "results/runs.csv", lambda r: r["run"])
    runs = index(results / "runs.csv", lambda r: r["run"])
    manifest = index(GRID / "records/manifest.csv", lambda r: r["run"])
    require(
        len(runs) == 90
        and len(manifest) == 63
        and set(manifest) == runs.keys() - prior.keys(),
        "I02 IDs",
    )
    require(all(runs[k] == r for k, r in prior.items()), "I01 controls")
    log = index(GRID / "records/training.csv", lambda r: (r["run"], int(r["epoch"])))
    require(len(log) == 1260, "I02 epochs")
    for name, row in manifest.items():
        require(row["status"] == "ok" and row["exit_code"] == "0", name)
        loss = [float(log[name, e]["val_nll_per_dim"]) for e in range(1, 21)]
        same(min(loss), runs[name]["val_nll"])
        same(loss.index(min(loss)) + 1, runs[name]["best_epoch"])
    by_seed = {(*condition(r), int(r["seed"])): r for r in runs.values()}
    conditions = index(results / "conditions.csv", condition)
    groups = {(ds, "gaussian" if v else "none", v) for ds in DATA for v in VAR}
    groups.update((ds, "uniform", 0.1) for ds in DATA)
    require(groups == conditions.keys(), "30 conditions")
    classes = index(results / "classes.csv", lambda r: (r["run"], r["negative"]))
    changes = index(
        results / "class_changes.csv", lambda r: (*condition(r), r["negative"])
    )
    require(len(classes) == 810 and len(changes) == 270, "I02 classes")
    for g, r in conditions.items():
        ds = g[0]
        names = (
            ["airplane", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]
            if ds == "cifar10"
            else LABELS
        )
        models = [by_seed[(*g, s)] for s in SEEDS]
        ctrl = [by_seed[ds, "none", 0, s] for s in SEEDS]
        for k in ("macro", "pooled", "val_nll", "delta_macro", "delta_val_nll"):
            vals = [float(x[k]) for x in models]
            same(mean(vals), r[k + "_mean"])
            same(stdev(vals), r[k + "_sd"])
            for s, val in enumerate(vals):
                same(val, r[f"{k}_s{s}"])
        for model, base in zip(models, ctrl):
            for k in ("macro", "val_nll"):
                same(float(model[k]) - float(base[k]), model["delta_" + k])
            same(
                mean(float(classes[model["run"], k]["auroc"]) for k in names),
                model["macro"],
            )
        for name in names:
            c = changes[(*g, name)]
            diffs = []
            for s in SEEDS:
                a = classes[models[s]["run"], name]
                b = classes[ctrl[s]["run"], name]
                diff = float(a["auroc"]) - float(b["auroc"])
                same(diff, c[f"s{s}"])
                same(diff, a["delta_vs_none"])
                diffs.append(diff)
            same(mean(diffs), c["delta_mean"])
            same(stdev(diffs), c["delta_sd"])
            same(sum(v > 0 for v in diffs), c["improved"])
    pairs = index(
        results / "paired.csv",
        lambda r: (*condition(r), float(r["reference_variance"])),
    )
    require(len(pairs) == 52, "I02 pairs")
    for (ds, noise, v, ref), r in pairs.items():
        cur = conditions[ds, noise, v]
        old = conditions[ds, "gaussian" if ref else "none", ref]
        delta = float(cur["macro_mean"]) - float(old["macro_mean"])
        same(r["delta_macro"], delta)
        same(r["low"], delta - 1.96 * float(r["test_se"]))
        same(r["high"], delta + 1.96 * float(r["test_se"]))
    print("I02 OK: 63 new + 27 reused, 30 conditions, 810 class AUROCs, 52 contrasts.")
    return by_seed


def manifold(controls):
    results = FLOW / "results"
    jobs = read(FLOW / "records/jobs.csv")
    required = Counter(
        (ds, str(s), p)
        for ds in DATA
        for s in SEEDS
        for p in ("train", "balanced", "full")
    )
    require(
        required
        == Counter(
            (j["dataset"], j["seed"], j["phase"]) for j in jobs if j["status"] == "ok"
        )
        and len(jobs) == 18,
        "I03 jobs",
    )
    same(round(sum(float(j["seconds"]) for j in jobs), 2), 3547.87)
    epochs = index(
        FLOW / "records/epochs.csv", lambda r: (r["run"], r["stage"], int(r["epoch"]))
    )
    require(len(epochs) == 120, "I03 epochs")
    for name in {j["run"] for j in jobs}:
        for stage in ("M", "D"):
            losses = [
                float(epochs[name, stage, i]["validation_loss"]) for i in range(1, 11)
            ]
            same(min(losses), losses[-1])
    formal = read(results / "matched.csv")
    extra = read(results / "exploratory.csv")
    scores = {(r["dataset"], r["method"], int(r["seed"])): r for r in formal + extra}
    summary = index(results / "summary.csv", lambda r: (r["dataset"], r["method"]))
    require(
        len(formal) == 36
        and len(extra) == 6
        and len(scores) == 42
        and len(summary) == 14,
        "I03 size",
    )
    require(all(r["method"] == "neg_log_volume" for r in extra), "exploratory split")
    for (ds, method), row in summary.items():
        vals = []
        diffs = []
        pooled = []
        for s in SEEDS:
            r = scores[ds, method, s]
            require(
                r["scope"] == "full"
                and int(r["n"]) == {"cifar10": 10000, "svhn": 26032}[ds],
                "test size",
            )
            v = mean(float(r[k]) for k in LABELS)
            same(v, r["macro"])
            same(v, row[f"s{s}"])
            if method.startswith("nvp_var"):
                var = float(method.removeprefix("nvp_var"))
                old = controls[ds, "gaussian" if var else "none", var, s]
                same(v, old["macro"])
                same(r["pooled"], old["pooled"])
            delta = v - float(scores[ds, "nvp_var0.1", s]["macro"])
            same(delta, row[f"delta_s{s}"])
            diffs.append(delta)
            vals.append(v)
            pooled.append(float(r["pooled"]))
        same(mean(vals), row["macro_mean"])
        same(stdev(vals), row["macro_sd"])
        same(mean(pooled), row["pooled_mean"])
        same(mean(diffs), row["delta_mean"])
    for ds, n in zip(DATA, (19, 27)):
        better = sum(
            float(scores[ds, "manifold", s][k]) > float(scores[ds, "nvp_var0.1", s][k])
            for k in LABELS
            for s in SEEDS
        )
        same(better, n)
    print("I03 OK: 6 models, 18 phases, 36 planned and 6 exploratory score sets.")


if __name__ == "__main__":
    runpy.run_path(str(FIRST / "results/check.py"), run_name="__main__")
    manifold(grid())
    print("96 distinct models, 1,920 epoch records.")

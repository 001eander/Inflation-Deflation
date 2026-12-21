"""从公开 CSV 重算汇总和配对差，交叉核对复核表。仅使用 Python 标准库。"""

import csv
from collections import defaultdict
from math import isclose, isfinite
from pathlib import Path
from statistics import mean, stdev

HERE = Path(__file__).resolve().parent
SEEDS = ("3", "4", "5")
PCA = {"pca500": "20", "k8": "8", "k12": "12", "adaptive": "adaptive"}


def read(file):
    with (HERE / (file + ".csv")).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def index(file, count, key="name"):
    rows = read(file)
    table = {r[key]: r for r in rows}
    assert len(rows) == len(table) == count, file
    return table


def equal(row, field, expected):
    assert isclose(float(row[field]), expected, rel_tol=1e-12, abs_tol=1e-14), (
        field,
        row,
    )


def main():
    if not __debug__:
        raise SystemExit("请使用普通 Python 模式运行，避免跳过断言。")
    models, groups = index("models", 45), index("groups", 15, "group")
    manifest, cpu = index("../records/manifest", 45), index("cpu_check", 45)
    nb = index("neighborhood", 12)
    assert models.keys() == manifest.keys() == cpu.keys()
    assert len({r["checkpoint_sha256"] for r in manifest.values()}) == 45
    assert nb.keys() == {f"{g}_seed{s}" for g in PCA for s in SEEDS}

    logs = defaultdict(list)
    for r in read("../records/training"):
        name = r["name"]
        assert all(r[k] == models[name][k] for k in ("group", "seed", "experiment"))
        assert isfinite(float(r["loss"])) and float(r["lr"]) > 0
        logs[name].append((int(r["step"]), float(r["seconds"])))
    for name, m in models.items():
        g, s = m["group"], m["seed"]
        assert name == f"{g}_seed{s}" and m["steps"] == "49999" and m["grid"] == "500"
        assert [n for n, t in logs[name]] == [*range(1000, 50000, 1000), 49999], name
        assert all(a[1] < b[1] for a, b in zip(logs[name], logs[name][1:]))
        equal(m, "train_seconds", logs[name][-1][1])
        assert all(
            manifest[name][k] == m[k]
            for k in ("protocol_id", "steps", "seed", "group", "experiment")
        )
        assert manifest[name]["checkpoint_sha256"] == cpu[name]["checkpoint_sha256"]
        equal(cpu[name], "gpu_ks", float(m["ks"]))
        equal(cpu[name], "absdiff_ks", abs(float(m["ks"]) - float(cpu[name]["cpu_ks"])))
        assert float(cpu[name]["absdiff_ks"]) < 1e-5
        assert bool(m["normalized_ks"]) == (g in PCA)
        if g in PCA:
            r, base = nb[name], f"pca500_seed{s}"
            assert (
                m["experiment"] == ("3" if g == "pca500" else "4")
                and r["protocol_id"] == m["protocol_id"]
            )
            assert r["group"] == ("k20" if g == "pca500" else g) and r["seed"] == s
            assert m["pca_k"] == r["pca_k"] == PCA[g] and m["pca_reference"] == "500"
            assert r["checkpoint_sha256"] == manifest[name]["checkpoint_sha256"]
            assert (
                r["reference_sha256"]
                == manifest[name]["reference_sha256"]
                == manifest[base]["reference_sha256"]
            )
            assert (
                r["rng"] == manifest[name]["rng_sha256"] == manifest[base]["rng_sha256"]
            )
            equal(r, "ks_minus_k20", float(m["ks"]) - float(models[base]["ks"]))
            for key in ("ks", "normalized_ks", "mass"):
                equal(r, key, float(m[key]))

    for g, row in groups.items():
        sample = [models[f"{g}_seed{s}"] for s in SEEDS]
        assert row["n"] == "3"
        equal(row, "ks_max", max(float(r["ks"]) for r in sample))
        for key in ("ks", "mass", "mass_error", "l1", "train_seconds", "normalized_ks"):
            values = [float(r[key]) for r in sample if r[key]]
            if values:
                equal(row, key + "_mean", mean(values))
                equal(row, key + "_sd", stdev(values))
            else:
                assert row[key + "_mean"] == row[key + "_sd"] == ""

    pairs = read("paired")
    assert len(pairs) == len({(r["left"], r["right"], r["seed"]) for r in pairs}) == 75
    assert len({(r["left"], r["right"]) for r in pairs}) == 25
    for r in pairs:
        a, b = (models[f"{r[k]}_seed{r['seed']}"] for k in ("left", "right"))
        for key in ("ks", "mass", "mass_error", "l1", "normalized_ks"):
            if a[key] and b[key]:
                equal(r, key + "_diff", float(a[key]) - float(b[key]))
            else:
                assert r[key + "_diff"] == ""

    print("核验通过  45 份模型  2,250 条训练记录  75 行配对差")
    print("方法               平均 KS    样本标准差  平均归一化 KS")
    for g, row in groups.items():
        norm = f"{float(row['normalized_ks_mean']):.6f}" if g in PCA else "—"
        print(
            f"{g:<18} {float(row['ks_mean']):.6f}   {float(row['ks_sd']):.6f}    {norm}"
        )


if __name__ == "__main__":
    main()

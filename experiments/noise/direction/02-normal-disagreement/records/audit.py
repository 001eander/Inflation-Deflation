"""实验五独立验算。用 cKDTree 检索，对居中坐标矩阵直接做 SVD。

python -B -X utf8 audit.py             # 全部参考库，通过后才写 audit.txt
python -B -X utf8 audit.py --sample    # 每档每个分割抽两库，仅输出到终端
"""

import argparse
import csv
import json
import math
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path

import numpy as np
from sampler import sample
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT.parent / "results"
PROTOCOL = ROOT / "protocol.json"
P = json.loads(PROTOCOL.read_text(encoding="utf-8-sig"))
N = P["queries_per_bank"]
SIZES = P["sizes"]
CUT = P["calibration_banks_per_size"]
PER_SIZE = P["banks_per_size"]
ANGLES = P["thresholds_deg"]
SCREENS = ("angle", "distance")
COUNTS = ("queries", "base_severe", "severe", "induced", "fixed")
DETECTION = ("flags", "tp", "fp", "fn", "tn")
DESIGNS = [(m, 0) for m in P["controls"]] + [(m, t) for m in SCREENS for t in ANGLES]


def require(ok, message):
    if not ok:
        raise ValueError(message)


def check(row, expected, label, tolerance=1e-9):
    for key, value in expected.items():
        actual = row[key]
        if value is None:
            matches = actual == ""
        elif isinstance(value, (int, np.integer)):
            matches = int(actual) == value
        else:
            matches = math.isclose(float(actual), value, abs_tol=tolerance, rel_tol=0.0)
        require(matches, f"{label} {key}: {actual!r} != {value}")


def rows(name, is_summary=False):
    data = {}
    with (RESULTS / name).open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file, strict=True)
        require(len(set(reader.fieldnames)) == len(reader.fieldnames), name)
        for row in reader:
            key = (row["split"], int(row["size"]))
            if not is_summary:
                key += (int(row["bank"]),)
            key += (row["method"], int(row["threshold"]))
            require(None not in row and None not in row.values(), f"缺列或多列 {key}")
            require(key not in data, f"重复记录 {key}")
            data[key] = row
    return data


def design():
    for size_index, size in enumerate(SIZES):
        for bank in range(PER_SIZE):
            offset = size_index * PER_SIZE + bank
            key = ("calibration" if bank < CUT else "test", size, bank)
            yield (
                key,
                (P["reference_seed_offset"] + offset, P["query_seed_offset"] + offset),
            )


def provenance(data):
    manifest = json.loads((ROOT / "manifest.json").read_text(encoding="utf-8-sig"))
    selection = json.loads((ROOT / "selection.json").read_text(encoding="utf-8-sig"))
    files = (
        "protocol.json",
        "calibration.csv",
        "test.csv",
        "banks.csv",
        "summary.csv",
        "selection.json",
    )
    for folder, names, field in (
        (ROOT, ("run.py", "protocol.json", "sampler.py"), "source"),
        (RESULTS, files, "files"),
    ):
        for name in names:
            file = (ROOT if name.endswith(".json") else folder) / name
            digest = sha256(file.read_bytes()).hexdigest()
            require(digest == manifest[field][name], f"{field} {name} 摘要不匹配")
    # The archived run and the published scripts use the same protocol and data.
    original = ROOT / "original"
    old = json.loads((original / "manifest.json").read_text(encoding="utf-8"))
    frozen = json.loads((original / "selection.json").read_text(encoding="utf-8"))
    require(
        sha256((original / "selection.json").read_bytes()).hexdigest()
        == old["files"]["selection.json"],
        "Original selection digest mismatch",
    )
    require(frozen["hashes"] == old["source"], "Original source hashes changed")
    for name in files:
        if name != "selection.json":
            require(
                old["files"][name] == manifest["files"][name],
                f"Replay differs for {name}",
            )
    require(
        {**frozen, "hashes": manifest["source"]} == selection,
        "Replay changed the calibration decision",
    )
    require(selection["hashes"] == manifest["source"], "校准与正式运行版本不同")
    require(
        selection["calibration_sha256"] == manifest["files"]["calibration.csv"],
        "校准记录不符",
    )
    require(
        manifest["source"]["protocol.json"] == manifest["files"]["protocol.json"],
        "协议不符",
    )
    for split, size in (("calibration", CUT), ("test", PER_SIZE - CUT)):
        require(manifest["counts"][split] == size * len(SIZES) * N, split)
        require(
            rows(split + ".csv") == {k: v for k, v in data.items() if k[0] == split},
            f"{split} 与合表不符",
        )


def bank_checks(data, banks):
    """无须原始预测即可验证的代数关系、各档嵌套性和逐库配额。"""
    require(len(data) == len(banks) * len(DESIGNS), "逐库记录数有误")
    groups = defaultdict(list)
    for key, (ref, query) in banks.items():
        base = int(data[key + ("k20", 0)]["severe"])
        small = data[key + ("k8", 0)]
        for method, t in DESIGNS:
            label = key + (method, t)
            row = data[label]
            fixed, induced = int(row["fixed"]), int(row["induced"])
            check(
                row,
                {
                    "ref_seed": ref,
                    "query_seed": query,
                    "queries": N,
                    "base_severe": base,
                    "severe": base - fixed + induced,
                },
                label,
            )
            require(0 <= fixed <= base and 0 <= induced <= N - base, label)
            require(
                all(0 <= float(row[c]) <= 90 for c in ("mean_deg", "p99_deg")), label
            )
            if method == "k20":
                require(fixed == induced == 0, label)
            if method in SCREENS:
                flags, tp, fp, fn, tn = (int(row[c]) for c in DETECTION)
                require(min(tp, fp, fn, tn) >= 0, label)
                check(
                    row, {"flags": tp + fp, "fn": base - tp, "tn": N - base - fp}, label
                )
                require(fixed <= min(tp, int(small["fixed"])), label)
                require(induced <= min(fp, int(small["induced"])), label)
                require(fixed <= int(row["improved"]) <= flags - induced, label)
                if method == "distance":
                    check(row, {"flags": int(data[key + ("angle", t)]["flags"])}, label)
                if t != ANGLES[0]:
                    prev = data[key + (method, ANGLES[ANGLES.index(t) - 1])]
                    for c in ("flags", "tp", "fp", "fixed", "induced", "improved"):
                        require(
                            int(row[c]) <= int(prev[c]), f"{label} 阈值嵌套失败 {c}"
                        )
            else:
                check(row, dict.fromkeys(DETECTION), label)
            for size in (0, key[1]):
                groups[key[0], size, method, t].append(row)
    return groups


def ratio(num, den):
    return num / den if den else None


def summaries(groups):
    table = rows("summary.csv", is_summary=True)
    require(groups.keys() == table.keys(), "汇总表组合不全或多余")
    for key, estimates in groups.items():
        row = table[key]
        n = len(estimates)
        expected = {c: sum(int(x[c]) for x in estimates) for c in COUNTS}
        expected.update(
            banks=n,
            mean_deg=math.fsum(float(x["mean_deg"]) for x in estimates) / n,
            p99_mean_deg=math.fsum(float(x["p99_deg"]) for x in estimates) / n,
            affected_banks=sum(int(x["base_severe"]) > 0 for x in estimates),
            severe_banks=sum(int(x["severe"]) > 0 for x in estimates),
        )
        if key[2] in SCREENS:
            det = {c: sum(int(x[c]) for x in estimates) for c in DETECTION}
            affected = [x for x in estimates if int(x["base_severe"])]
            recall_sum = math.fsum(
                int(x["tp"]) / int(x["base_severe"]) for x in affected
            )
            expected.update(det)
            expected.update(
                recall=ratio(det["tp"], expected["base_severe"]),
                precision=ratio(det["tp"], det["flags"]),
                fpr=ratio(det["fp"], det["tn"] + det["fp"]),
                flag_rate=det["flags"] / expected["queries"],
                banks_with_misses=sum(int(x["fn"]) > 0 for x in estimates),
                bank_mean_recall=ratio(recall_sum, len(affected)),
                warnings_in_clean_banks=sum(
                    int(x["flags"]) > 0 and int(x["base_severe"]) == 0
                    for x in estimates
                ),
            )
        else:
            expected.update(
                dict.fromkeys(
                    (
                        *DETECTION,
                        "recall",
                        "precision",
                        "fpr",
                        "flag_rate",
                        "banks_with_misses",
                        "bank_mean_recall",
                        "warnings_in_clean_banks",
                    )
                )
            )
        if estimates[0]["improved"] != "":
            expected["improved"] = sum(int(x["improved"]) for x in estimates)
        check(row, expected, key)
    return table


def choose(groups):
    """先合并校准计数再求召回率，不按各库的召回率取平均。"""
    recalls = {}
    selection = json.loads((ROOT / "selection.json").read_text(encoding="utf-8-sig"))
    curve = {row["threshold"]: row for row in selection["calibration"]}
    require(
        set(curve) == set(ANGLES) and len(selection["calibration"]) == len(ANGLES),
        "选择阈值档数异常",
    )
    for t in ANGLES:
        items = groups["calibration", 0, "angle", t]
        tp = sum(int(x["tp"]) for x in items)
        missed = sum(int(x["fn"]) for x in items)
        flags = sum(int(x["flags"]) for x in items)
        recalls[t] = ratio(tp, tp + missed)
        check(
            curve[t],
            {
                "flags": flags,
                "tp": tp,
                "fn": missed,
                "precision": ratio(tp, flags),
                "recall": recalls[t],
            },
            f"校准 {t}°",
        )
    eligible = [
        t for t, r in recalls.items() if r is not None and r >= P["target_recall"]
    ]
    chosen = max(eligible, default=10)
    require(eligible == selection["eligible"], "候选阈值不一致")
    check(
        selection, {"selected_deg": chosen, "recall_target": P["target_recall"]}, "阈值"
    )
    return chosen, recalls


def resampling(data, chosen):
    """按参考库出现次数加权复算配对区间。同档不同方法共享抽样频数。"""
    files = [RESULTS / name for name in ("bank_comparisons.csv", "intervals.csv")]
    if not any(f.exists() for f in files):
        return "尚无逐库胜负表与区间表，本次未核对区间。"
    tables = []
    for path in files:
        with path.open(encoding="utf-8-sig", newline="") as f:
            keyed = {}
            for r in csv.DictReader(f, strict=True):
                key = (
                    int(r["size"]),
                    int(r["threshold"]),
                    r.get("comparator"),
                    r["metric"],
                )
                require(key not in keyed, f"重复 {key}")
                keyed[key] = r
            tables.append(keyed)
    wins, intervals = tables
    nwin, nci = len(wins), len(intervals)
    rng = np.random.default_rng(7100000)
    n = PER_SIZE - CUT
    draws = 2000
    weights = {}
    for size in SIZES:
        indices = rng.integers(n, size=(draws, n))
        weights[size] = np.vstack(
            [np.ones(n), *(np.bincount(row, minlength=n) for row in indices)]
        )
    cols = ("tp", "fp", "fn", "tn", "severe", "mean_deg")
    for t in sorted({chosen, P["baseline_deg"]}):
        for size in [*SIZES, 0]:
            sizes = SIZES if not size else [size]
            w = np.hstack([weights[s] for s in sizes])
            totals, values = {}, {}
            for m in (*SCREENS, *P["controls"]):
                rows_here = [
                    data["test", s, i, m, t if m in SCREENS else 0]
                    for s in sizes
                    for i in range(CUT, PER_SIZE)
                ]
                vals = np.array([[float(r[c] or 0) for c in cols] for r in rows_here])
                values[m] = dict(zip(cols, vals.T))
                totals[m] = dict(zip(cols, np.einsum("ij,jk->ik", w, vals).T))
            metrics = {}
            with np.errstate(invalid="ignore"):
                for m in SCREENS:
                    a = totals[m]
                    metrics[m + "_recall_pct"] = 100 * a["tp"] / (a["tp"] + a["fn"])
                    metrics[m + "_precision_pct"] = 100 * a["tp"] / (a["tp"] + a["fp"])
                    metrics[m + "_fpr_pct"] = 100 * a["fp"] / (a["fp"] + a["tn"])
            metrics["angle_minus_distance_recall_pp"] = (
                metrics["angle_recall_pct"] - metrics["distance_recall_pct"]
            )
            for m in ("distance", *P["controls"]):
                if size:
                    for col in (("tp",) if m == "distance" else ()) + (
                        "severe",
                        "mean_deg",
                    ):
                        reward = 1 if col == "tp" else -1
                        delta = reward * (values["angle"][col] - values[m][col])
                        key = (size, t, m, col)
                        check(
                            wins.pop(key),
                            {
                                "angle_better": (delta > 1e-10).sum(),
                                "tied": (np.abs(delta) <= 1e-10).sum(),
                                "angle_worse": (delta < -1e-10).sum(),
                            },
                            key,
                        )
                for col, name in (
                    ("mean_deg", "mean_deg"),
                    ("severe", "severe_per_10000"),
                ):
                    diff = totals["angle"][col] - totals[m][col]
                    metrics[f"angle_minus_{m}_{name}"] = diff / w.shape[1]
            for name, v in metrics.items():
                if np.isfinite(v[0]):
                    valid = v[1:][np.isfinite(v[1:])]
                    lo, hi = np.quantile(valid, [0.025, 0.975])
                    key = (size, t, None, name)
                    check(
                        intervals.pop(key),
                        {
                            "point": v[0],
                            "lower95": lo,
                            "upper95": hi,
                            "usable": len(valid),
                        },
                        key,
                    )
    require(not wins and not intervals, "额外的逐库比较或置信区间记录")
    return (
        f"核对 {nwin} 行逐库胜负。按规模分层，整库配对重抽 {draws:,} 次，"
        f"复算 {nci} 行点估计、95% 区间和有效次数。"
    )


def angle(a, b):
    # atan2 避免极小角的 arccos 舍入问题，绝对点积忽略轴的正负朝向。
    return np.degrees(
        np.arctan2(
            np.linalg.norm(np.cross(a, b), axis=1), np.abs(np.einsum("ij,ij->i", a, b))
        )
    )


def replay(item):
    """独立重算一库，不读取主程序的筛选结果、法向量或预测。"""
    key, (ref_seed, query_seed) = item
    ref = sample(np.random.RandomState(ref_seed), key[1])
    rng = np.random.RandomState(query_seed)
    batch = P["query_batch"]
    x = np.vstack([sample(rng, batch) for _ in range(N // batch)])
    tree = cKDTree(ref)
    distances, idx = tree.query(x, k=20)
    radius = np.median(tree.query(ref, k=13)[0][:, -1])
    normals = {}
    for k in (8, 12, 20):
        cloud = ref[idx[:, :k]]
        cloud -= cloud.mean(axis=1, keepdims=True)
        normals[f"k{k}"] = np.linalg.svd(cloud, full_matrices=False)[2][:, -1, :]
    normals["adaptive"] = np.where(
        distances[:, 19:20] <= radius,
        normals["k20"],
        np.where(distances[:, 11:12] <= radius, normals["k12"], normals["k8"]),
    )
    gap = angle(normals["k8"], normals["k20"])
    order = np.lexsort((np.arange(N), -distances[:, -1]))
    error = {name: angle(normal, x) for name, normal in normals.items()}
    base = error["k20"] >= P["severe_deg"]
    out = {}
    for method, t in DESIGNS:
        expected = {}
        if method in SCREENS:
            mark = gap > t
            if method == "distance":
                quota = mark.sum()
                mark = np.zeros(N, dtype=bool)
                mark[order[:quota]] = True
            err = np.where(mark, error["k8"], error["k20"])
            expected.update(
                flags=mark.sum(),
                tp=(mark & base).sum(),
                fp=(mark & ~base).sum(),
                fn=(~mark & base).sum(),
                tn=(~mark & ~base).sum(),
            )
        else:
            err = error[method]
        bad = err >= P["severe_deg"]
        expected.update(
            severe=bad.sum(),
            fixed=(base & ~bad).sum(),
            induced=(~base & bad).sum(),
            base_severe=base.sum(),
            mean_deg=err.mean(),
            p99_deg=np.quantile(err, 0.99),
            improved=(err < error["k20"]).sum(),
        )
        out[method, t] = expected
    return key, out


def geometry(banks, data, sample_only):
    plan = list(banks.items())
    if sample_only:
        plan = [item for item in plan if item[0][-1] in (0, CUT - 1, CUT, PER_SIZE - 1)]
    worst = 0.0
    with ProcessPoolExecutor(max_workers=P["workers"]) as pool:
        for key, values in pool.map(replay, plan):
            for pair, expected in values.items():
                row = data[key + pair]
                if not row["improved"] and pair[0] not in SCREENS:
                    del expected["improved"]
                check(row, expected, key + pair, tolerance=1e-7)
                for name in ("mean_deg", "p99_deg"):
                    worst = max(worst, abs(float(row[name]) - expected[name]))
    return len(plan), worst


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample", action="store_true")
    args = parser.parse_args()
    banks = dict(design())
    require(
        len(banks) * N == 8_000_000 and N % P["query_batch"] == 0, "查询总数或分批异常"
    )
    require(
        len({s for seeds in banks.values() for s in seeds}) == 2 * len(banks),
        "种子冲突",
    )
    data = rows("banks.csv")
    provenance(data)
    grouped = bank_checks(data, banks)
    table = summaries(grouped)
    chosen, recalls = choose(grouped)
    paired = resampling(data, chosen)
    count, worst = geometry(banks, data, args.sample)
    report = [
        "D05 方向分歧实验独立审计通过" + ("（抽检）" if args.sample else "（全量）"),
        f"参考库 {len(banks)} 份，逐库记录 {len(data):,} 行，汇总 {len(table)} 行。",
        f"唯一的库与查询序号组合 {len(banks) * N:,}，每组共享这批点，不重复计入样本量。",
        f"校准 {CUT * len(SIZES) * N:,}，测试 {(PER_SIZE - CUT) * len(SIZES) * N:,}，参考与查询种子无重用。",
        "校准与测试分表逐行匹配合表，源文件与结果文件的 SHA256 均与清单一致。",
        "逐库核对标记数、TP/FP/FN/TN、严重错误数、纠正与引入数、等量距离对照、阈值嵌套。",
        "复算各档与合计的计数、均值、各库第 99 百分位的平均值、合并召回率、逐库平均召回率及无事件库预警数。",
        paired,
        f"cKDTree + 居中 SVD 独立重算 {count} 份参考库，共 {count * N:,} 个查询点。",
        f"各方法重算计数一致，平均角度及第 99 百分位的最大绝对差 {worst:.3g} 度。",
        "校准集合并召回率 "
        + "  ".join(
            f"{t}° {r:.6%}" if r is not None else f"{t}° 无分母"
            for t, r in recalls.items()
        ),
        f"按校准集选择 {chosen}°，与 selection.json 一致。测试集不参与选阈值。",
    ]
    for threshold in sorted({chosen, P["baseline_deg"]}):
        for method in SCREENS:
            row = table["test", 0, method, threshold]
            report.append(
                f"测试 {method} {threshold}° 标记 {row['flags']}，漏报 {row['fn']}，"
                f"原严重错误 {row['base_severe']}，纠正 {row['fixed']}，"
                f"新引入 {row['induced']}，剩余 {row['severe']}。"
            )
    report.append("仅核对几何误差、筛查和统计汇总，不涉及 Flow 训练或 KS。")
    for path in (
        PROTOCOL,
        ROOT / "sampler.py",
        RESULTS / "banks.csv",
        RESULTS / "summary.csv",
        ROOT / "selection.json",
        RESULTS / "bank_comparisons.csv",
        RESULTS / "intervals.csv",
    ):
        if path.exists():
            report.append(
                f"SHA256 {sha256(path.read_bytes()).hexdigest()}  {path.name}"
            )
    text = "\n".join(report) + "\n"
    print(text, end="")
    if not args.sample:
        (ROOT / "audit.txt").write_text(text, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()

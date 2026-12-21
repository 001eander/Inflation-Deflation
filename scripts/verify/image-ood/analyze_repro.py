#!/usr/bin/env python
"""Aggregate reproduction runs and compare them with the archived PR #8 tables.

Reads only outputs/diagnostics/image_ood_repro and the public archive tables
under experiments/image-ood; writes summary tables and a Markdown report to
outputs/diagnostics/image_ood_repro/summary/.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[2]
ARCHIVE_ROOT = REPO_ROOT / "experiments/image-ood"
DEFAULT_REPRO_ROOT = REPO_ROOT / "outputs/diagnostics/image_ood_repro"
DEFAULT_SUMMARY_DIR = DEFAULT_REPRO_ROOT / "summary"
SEEDS = [0, 1, 2]
KEY_CONDITIONS = [
    ("none", 0.0),
    ("gaussian", 0.01),
    ("gaussian", 0.1),
    ("uniform", 0.1),
    ("gaussian", 1.0),
    ("gaussian", 100.0),
]
CIFAR_LABELS = ["0", "2", "3", "4", "5", "6", "7", "8", "9"]
CIFAR_NAMES = [
    "airplane",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
]
NAME_TO_ARCHIVE_LABEL = dict(zip(CIFAR_NAMES, CIFAR_LABELS))


def load_nvp_runs(root: Path) -> pd.DataFrame:
    rows = []
    for path in sorted((root / "nvp").glob("*/*/metrics.json")):
        with path.open(encoding="utf-8") as handle:
            record = json.load(handle)
        rows.append(
            {
                "dataset": record["dataset"],
                "noise": record["noise"],
                "variance": float(record["variance"]),
                "seed": int(record["seed"]),
                "macro": float(record["macro"]),
                "pooled": float(record["pooled"]),
                "val_nll": float(record["val_nll"]),
                "best_epoch": int(record["best_epoch"]),
                "seconds_train": float(record["seconds_train"]),
                "seconds_eval": float(record["seconds_eval"]),
                "params": int(record["params"]),
                "run_dir": str(path.parent),
                "per_class": record["per_class"],
            }
        )
    return pd.DataFrame(rows)


def load_mflow_runs(root: Path) -> pd.DataFrame:
    rows = []
    for path in sorted((root / "mflow").glob("*/*/metrics.json")):
        with path.open(encoding="utf-8") as handle:
            record = json.load(handle)
        rows.append(
            {
                "dataset": record["dataset"],
                "seed": int(record["seed"]),
                "methods": record["methods"],
                "best_epoch_M": int(record["best_epoch_M"]),
                "best_epoch_D": int(record["best_epoch_D"]),
                "val_mse": float(record["val_mse"]),
                "val_latent_nll": float(record["val_latent_nll"]),
                "params_total": int(record["params_total"]),
                "seconds_M": float(record["seconds_M"]),
                "seconds_D": float(record["seconds_D"]),
                "seconds_eval": float(record["seconds_eval"]),
                "seconds_total": float(record["seconds_total"]),
                "run_dir": str(path.parent),
            }
        )
    return pd.DataFrame(rows)


def mean_sd(values: list[float]) -> tuple[float, float]:
    arr = np.asarray(values, dtype=float)
    if arr.size == 0:
        return float("nan"), float("nan")
    sd = float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0
    return float(arr.mean()), sd


def build_conditions(nvp: pd.DataFrame) -> pd.DataFrame:
    rows = []
    if nvp.empty:
        return pd.DataFrame()
    keys = ["dataset", "noise", "variance"]
    for (dataset, noise, variance), group in nvp.groupby(keys, sort=True):
        by_seed = {int(r.seed): r for r in group.itertuples()}
        base = {
            int(r.seed): r
            for r in nvp[
                (nvp.dataset == dataset) & (nvp.noise == "none") & (nvp.variance == 0.0)
            ].itertuples()
        }
        row = {
            "dataset": dataset,
            "noise": noise,
            "variance": float(variance),
            "n_seeds": len(by_seed),
        }
        for key in ("macro", "pooled", "val_nll"):
            values = [float(getattr(by_seed[s], key)) for s in SEEDS if s in by_seed]
            mean, sd = mean_sd(values)
            row[f"{key}_mean"] = mean
            row[f"{key}_sd"] = sd
            for s in SEEDS:
                row[f"{key}_s{s}"] = (
                    float(getattr(by_seed[s], key)) if s in by_seed else float("nan")
                )
        deltas_macro = {}
        deltas_nll = {}
        for s in SEEDS:
            if s in by_seed and s in base:
                deltas_macro[s] = float(by_seed[s].macro) - float(base[s].macro)
                deltas_nll[s] = float(by_seed[s].val_nll) - float(base[s].val_nll)
            else:
                deltas_macro[s] = float("nan")
                deltas_nll[s] = float("nan")
        for prefix, deltas in (
            ("delta_macro", deltas_macro),
            ("delta_val_nll", deltas_nll),
        ):
            values = [deltas[s] for s in SEEDS if not math.isnan(deltas[s])]
            mean, sd = mean_sd(values)
            row[f"{prefix}_mean"] = mean
            row[f"{prefix}_sd"] = sd
            for s in SEEDS:
                row[f"{prefix}_s{s}"] = deltas[s]
        row["seeds_macro_up"] = int(sum(deltas_macro[s] > 0 for s in SEEDS))
        row["seeds_nll_down"] = int(sum(deltas_nll[s] < 0 for s in SEEDS))
        rows.append(row)
    return pd.DataFrame(rows)


def load_archive_conditions() -> pd.DataFrame:
    path = ARCHIVE_ROOT / "02-gaussian-grid/results/conditions.csv"
    return pd.read_csv(path, encoding="utf-8-sig")


def build_mflow_summary(nvp: pd.DataFrame, mflow: pd.DataFrame) -> pd.DataFrame:
    rows = []
    datasets = sorted(set(nvp.dataset.unique()) | set(mflow.dataset.unique()))
    for dataset in datasets:
        methods: dict[str, dict[int, dict]] = {}
        # Real NVP reference conditions from our own reproduction.
        for method, noise, variance in (
            ("nvp_var0", "none", 0.0),
            ("nvp_var0.1", "gaussian", 0.1),
            ("nvp_var100", "gaussian", 100.0),
        ):
            sub = nvp[
                (nvp.dataset == dataset)
                & (nvp.noise == noise)
                & (nvp.variance == variance)
            ]
            if not sub.empty:
                methods[method] = {
                    int(r.seed): {
                        "macro": float(r.macro),
                        "pooled": float(r.pooled),
                        "per_class": r.per_class,
                    }
                    for r in sub.itertuples()
                }
        sub_m = mflow[mflow.dataset == dataset]
        for r in sub_m.itertuples():
            for method, result in r.methods.items():
                methods.setdefault(method, {})[int(r.seed)] = {
                    "macro": float(result["macro"]),
                    "pooled": float(result["pooled"]),
                    "per_class": result["per_class"],
                }
        reference = methods.get("nvp_var0.1", {})
        for method, per_seed in methods.items():
            row = {"dataset": dataset, "method": method}
            values = [per_seed[s]["macro"] for s in SEEDS if s in per_seed]
            pooled = [per_seed[s]["pooled"] for s in SEEDS if s in per_seed]
            mean, sd = mean_sd(values)
            row["macro_mean"] = mean
            row["macro_sd"] = sd
            mean, sd = mean_sd(pooled)
            row["pooled_mean"] = mean
            row["pooled_sd"] = sd
            for s in SEEDS:
                row[f"s{s}"] = per_seed[s]["macro"] if s in per_seed else float("nan")
            deltas = []
            for s in SEEDS:
                if s in per_seed and s in reference:
                    d = per_seed[s]["macro"] - reference[s]["macro"]
                else:
                    d = float("nan")
                row[f"delta_s{s}"] = d
                if not math.isnan(d):
                    deltas.append(d)
            mean, _ = mean_sd(deltas)
            row["delta_mean"] = mean
            rows.append(row)
    return pd.DataFrame(rows)


def build_by_class(nvp: pd.DataFrame, mflow: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for dataset in sorted(mflow.dataset.unique()):
        # Build lookup: method -> seed -> per_class dict
        methods: dict[str, dict[int, dict[str, float]]] = {}
        nvp_ref = nvp[
            (nvp.dataset == dataset) & (nvp.noise == "gaussian") & (nvp.variance == 0.1)
        ]
        if not nvp_ref.empty:
            methods["nvp_var0.1"] = {
                int(r.seed): r.per_class for r in nvp_ref.itertuples()
            }
        for r in mflow[mflow.dataset == dataset].itertuples():
            for method, result in r.methods.items():
                methods.setdefault(method, {})[int(r.seed)] = result["per_class"]
        names = sorted(
            next(iter(methods["manifold"].values())).keys(),
            key=lambda x: (
                int(x) if x.isdigit() else CIFAR_LABELS.index(NAME_TO_ARCHIVE_LABEL[x])
            ),
        )
        for name in names:
            row = {"dataset": dataset, "negative": name}
            ref = methods.get("nvp_var0.1", {})
            man = methods.get("manifold", {})
            lat = methods.get("latent", {})
            contrasts = []
            vol_gains = []
            for s in SEEDS:
                m_val = man.get(s, {}).get(name, float("nan"))
                r_val = ref.get(s, {}).get(name, float("nan"))
                l_val = lat.get(s, {}).get(name, float("nan"))
                row[f"manifold_s{s}"] = m_val
                row[f"nvp_var0.1_s{s}"] = r_val
                contrast = m_val - r_val
                row[f"contrast_s{s}"] = contrast
                if not math.isnan(contrast):
                    contrasts.append(contrast)
                vol = m_val - l_val
                row[f"volume_gain_s{s}"] = vol
                if not math.isnan(vol):
                    vol_gains.append(vol)
            mean, sd = mean_sd(contrasts)
            row["contrast_mean"] = mean
            row["contrast_sd"] = sd
            row["improved"] = int(sum(c > 0 for c in contrasts))
            mean, sd = mean_sd(vol_gains)
            row["volume_gain_mean"] = mean
            row["volume_improved"] = int(sum(c > 0 for c in vol_gains))
            rows.append(row)
    return pd.DataFrame(rows)


def compare_archive_conditions(
    conditions: pd.DataFrame, archive: pd.DataFrame
) -> pd.DataFrame:
    rows = []
    if conditions.empty:
        return pd.DataFrame()
    for (dataset, noise, variance), group in conditions.groupby(
        ["dataset", "noise", "variance"], sort=True
    ):
        match = archive[
            (archive.dataset == dataset)
            & (archive.noise == noise)
            & (np.isclose(archive.variance.astype(float), float(variance)))
        ]
        row = {
            "dataset": dataset,
            "noise": noise,
            "variance": float(variance),
            "repro_macro_mean": float(group.iloc[0]["macro_mean"]),
            "repro_macro_sd": float(group.iloc[0]["macro_sd"]),
            "repro_val_nll_mean": float(group.iloc[0]["val_nll_mean"]),
            "repro_val_nll_sd": float(group.iloc[0]["val_nll_sd"]),
        }
        if len(match) == 1:
            a = match.iloc[0]
            row.update(
                {
                    "archive_macro_mean": float(a["macro_mean"]),
                    "archive_macro_sd": float(a["macro_sd"]),
                    "archive_val_nll_mean": float(a["val_nll_mean"]),
                    "archive_val_nll_sd": float(a["val_nll_sd"]),
                    "macro_diff": row["repro_macro_mean"] - float(a["macro_mean"]),
                    "val_nll_diff": row["repro_val_nll_mean"]
                    - float(a["val_nll_mean"]),
                }
            )
            for s in SEEDS:
                row[f"archive_macro_s{s}"] = float(a[f"macro_s{s}"])
                row[f"repro_macro_s{s}"] = float(group.iloc[0][f"macro_s{s}"])
                row[f"archive_val_nll_s{s}"] = float(a[f"val_nll_s{s}"])
                row[f"repro_val_nll_s{s}"] = float(group.iloc[0][f"val_nll_s{s}"])
        rows.append(row)
    return pd.DataFrame(rows)


def compare_archive_mflow(summary: pd.DataFrame) -> pd.DataFrame:
    path = ARCHIVE_ROOT / "03-mflow/results/summary.csv"
    archive = pd.read_csv(path, encoding="utf-8-sig")
    rows = []
    for dataset, method in summary[["dataset", "method"]].itertuples(index=False):
        sub = summary[(summary.dataset == dataset) & (summary.method == method)]
        match = archive[(archive.dataset == dataset) & (archive.method == method)]
        if sub.empty:
            continue
        row = {
            "dataset": dataset,
            "method": method,
            "repro_macro_mean": float(sub.iloc[0]["macro_mean"]),
            "repro_macro_sd": float(sub.iloc[0]["macro_sd"]),
            "repro_pooled_mean": float(sub.iloc[0]["pooled_mean"]),
        }
        if len(match) == 1:
            a = match.iloc[0]
            row.update(
                {
                    "archive_macro_mean": float(a["macro_mean"]),
                    "archive_macro_sd": float(a["macro_sd"]),
                    "archive_pooled_mean": float(a["pooled_mean"]),
                    "macro_diff": row["repro_macro_mean"] - float(a["macro_mean"]),
                    "pooled_diff": row["repro_pooled_mean"] - float(a["pooled_mean"]),
                }
            )
            for s in SEEDS:
                row[f"archive_s{s}"] = float(a[f"s{s}"])
                row[f"repro_s{s}"] = float(sub.iloc[0][f"s{s}"])
        rows.append(row)
    return pd.DataFrame(rows)


def archive_by_class_contrast(dataset: str) -> dict[str, dict[str, float]]:
    path = ARCHIVE_ROOT / "03-mflow/results/matched.csv"
    matched = pd.read_csv(path, encoding="utf-8-sig")
    sub = matched[matched.dataset == dataset]
    out: dict[str, dict[str, float]] = {}
    for name, label in (
        zip(CIFAR_NAMES, CIFAR_LABELS)
        if dataset == "cifar10"
        else ((str(d), str(d)) for d in range(10) if d != 1)
    ):
        deltas = []
        vol_deltas = []
        for s in SEEDS:
            man = sub[(sub.seed == s) & (sub.method == "manifold")]
            lat = sub[(sub.seed == s) & (sub.method == "latent")]
            nvp = sub[(sub.seed == s) & (sub.method == "nvp_var0.1")]
            if len(man) == 1 and len(nvp) == 1:
                deltas.append(float(man.iloc[0][label]) - float(nvp.iloc[0][label]))
            if len(man) == 1 and len(lat) == 1:
                vol_deltas.append(float(man.iloc[0][label]) - float(lat.iloc[0][label]))
        out[name] = {
            "delta_mean": float(np.mean(deltas)) if deltas else float("nan"),
            "improved": int(sum(d > 0 for d in deltas)),
            "volume_gain_mean": float(np.mean(vol_deltas))
            if vol_deltas
            else float("nan"),
        }
    return out


def fmt(value: float, digits: int = 6) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "—"
    return f"{value:+.{digits}f}" if False else f"{value:.{digits}f}"


def build_report(
    nvp: pd.DataFrame,
    mflow: pd.DataFrame,
    conditions: pd.DataFrame,
    mflow_summary: pd.DataFrame,
    by_class: pd.DataFrame,
    cond_cmp: pd.DataFrame,
    mflow_cmp: pd.DataFrame,
) -> str:
    lines: list[str] = []
    lines.append("# 图像 OOD 复现小结")
    lines.append("")
    lines.append(
        "本报告由 `scripts/verify/image-ood/analyze_repro.py` 自动生成，"
        "只读取本次复现输出与 PR #8 归档表，不改动任何归档文件。"
    )
    lines.append("")
    lines.append("## 运行概况")
    lines.append("")
    lines.append(f"- NVP 已完成 run 数：{len(nvp)}")
    lines.append(f"- M-flow 已完成模型数：{len(mflow)}")
    expected_nvp = 2 * len(KEY_CONDITIONS) * len(SEEDS)
    lines.append(
        f"- 计划 NVP run 数：{expected_nvp}；计划 M-flow 模型数：{2 * len(SEEDS)}"
    )
    if not nvp.empty:
        lines.append(
            f"- 单次 NVP 训练耗时中位数：{nvp['seconds_train'].median():.1f} s；"
            f"验证评估耗时中位数：{nvp['seconds_eval'].median():.1f} s"
        )
    if not mflow.empty:
        lines.append(
            f"- M-flow 总耗时（中位数）：{mflow['seconds_total'].median():.1f} s"
        )
    lines.append("")

    lines.append("## 关键条件：复现与归档对照")
    lines.append("")
    lines.append(
        "| 数据集 | 条件 | 复现宏平均 AUROC | 归档宏平均 AUROC | 差值 | "
        "复现验证 NLL/维 | 归档验证 NLL/维 |"
    )
    lines.append("|---|---|---:|---:|---:|---:|---:|")
    if not cond_cmp.empty:
        for r in cond_cmp.itertuples():
            cond = "无噪声" if r.noise == "none" else f"{r.noise} σ²={r.variance:g}"
            lines.append(
                f"| {r.dataset} | {cond} | {r.repro_macro_mean:.6f} | "
                f"{getattr(r, 'archive_macro_mean', float('nan')):.6f} | "
                f"{getattr(r, 'macro_diff', float('nan')):+.6f} | "
                f"{r.repro_val_nll_mean:.6f} | "
                f"{getattr(r, 'archive_val_nll_mean', float('nan')):.6f} |"
            )
    lines.append("")

    lines.append("## 关键现象核对")
    lines.append("")
    lines.append("### 1. 弱噪声（高斯 σ²=0.1）相对无噪声")
    lines.append("")
    lines.append("| 数据集 | 复现 ΔAUROC | 复现 ΔNLL/维 | 归档 ΔAUROC | 归档 ΔNLL/维 |")
    lines.append("|---|---:|---:|---:|---:|")
    if not cond_cmp.empty:
        for dataset in sorted(cond_cmp.dataset.unique()):
            sub = cond_cmp[
                (cond_cmp.dataset == dataset)
                & (cond_cmp.noise == "gaussian")
                & (np.isclose(cond_cmp.variance, 0.1))
            ]
            if sub.empty:
                continue
            r = sub.iloc[0]
            arch_conditions = load_archive_conditions_valid()
            arch = arch_conditions[
                (arch_conditions.dataset == dataset)
                & (arch_conditions.noise == "gaussian")
                & (np.isclose(arch_conditions.variance, 0.1))
            ]
            arch_dm = (
                float(arch.iloc[0]["delta_macro_mean"]) if len(arch) else float("nan")
            )
            arch_dn = (
                float(arch.iloc[0]["delta_val_nll_mean"]) if len(arch) else float("nan")
            )
            rep = conditions[
                (conditions.dataset == dataset)
                & (conditions.noise == "gaussian")
                & (np.isclose(conditions.variance, 0.1))
            ]
            rep_dm = (
                float(rep.iloc[0]["delta_macro_mean"]) if len(rep) else float("nan")
            )
            rep_dn = (
                float(rep.iloc[0]["delta_val_nll_mean"]) if len(rep) else float("nan")
            )
            lines.append(
                f"| {dataset} | {rep_dm:+.6f} | {rep_dn:+.6f} | "
                f"{arch_dm:+.6f} | {arch_dn:+.6f} |"
            )
    lines.append("")

    lines.append("### 2. 强噪声（高斯 σ²=100）相对无噪声")
    lines.append("")
    lines.append("| 数据集 | 复现 ΔAUROC | 复现 ΔNLL/维 | 归档 ΔAUROC | 归档 ΔNLL/维 |")
    lines.append("|---|---:|---:|---:|---:|")
    if not conditions.empty:
        for dataset in sorted(conditions.dataset.unique()):
            rep = conditions[
                (conditions.dataset == dataset)
                & (conditions.noise == "gaussian")
                & (np.isclose(conditions.variance, 100.0))
            ]
            arch = load_archive_conditions_valid()
            arch = arch[
                (arch.dataset == dataset)
                & (arch.noise == "gaussian")
                & (np.isclose(arch.variance, 100.0))
            ]
            if rep.empty:
                continue
            lines.append(
                f"| {dataset} | {float(rep.iloc[0]['delta_macro_mean']):+.6f} | "
                f"{float(rep.iloc[0]['delta_val_nll_mean']):+.6f} | "
                f"{float(arch.iloc[0]['delta_macro_mean']) if len(arch) else float('nan'):+.6f} | "
                f"{float(arch.iloc[0]['delta_val_nll_mean']) if len(arch) else float('nan'):+.6f} |"
            )
    lines.append("")

    lines.append("### 3. 拟合改善与排序改善是否同向")
    lines.append("")
    lines.append(
        "下表统计同一条件相对无噪声、三个种子中 ΔNLL<0 的个数与 "
        "ΔAUROC>0 的个数（归档来自 conditions.csv，复现来自本次运行）。"
    )
    lines.append("")
    lines.append(
        "| 数据集 | 条件 | 复现 NLL改善种子 | 复现 AUROC改善种子 | "
        "归档 NLL改善种子 | 归档 AUROC改善种子 |"
    )
    lines.append("|---|---|---:|---:|---:|---:|")
    archive_conditions = load_archive_conditions_valid()
    if not conditions.empty:
        for dataset in sorted(conditions.dataset.unique()):
            for noise, variance in (("gaussian", 1.0), ("gaussian", 100.0)):
                rep = conditions[
                    (conditions.dataset == dataset)
                    & (conditions.noise == noise)
                    & (np.isclose(conditions.variance, variance))
                ]
                if rep.empty:
                    continue
                a = archive_conditions[
                    (archive_conditions.dataset == dataset)
                    & (archive_conditions.noise == noise)
                    & (np.isclose(archive_conditions.variance, variance))
                ]
                lines.append(
                    f"| {dataset} | {noise} σ²={variance:g} | "
                    f"{int(rep.iloc[0]['seeds_nll_down'])}/3 | "
                    f"{int(rep.iloc[0]['seeds_macro_up'])}/3 | "
                    f"{int(a.iloc[0]['seeds_nll_down']) if len(a) else 0}/3 | "
                    f"{int(a.iloc[0]['seeds_macro_up']) if len(a) else 0}/3 |"
                )
    lines.append("")

    lines.append("## M-flow 结果与对照")
    lines.append("")
    lines.append(
        "| 数据集 | 方法 | 复现宏平均 AUROC | 归档宏平均 AUROC | 差值 | "
        "复现合并 AUROC | 归档合并 AUROC |"
    )
    lines.append("|---|---|---:|---:|---:|---:|---:|")
    if not mflow_cmp.empty:
        order = [
            "nvp_var0",
            "nvp_var0.1",
            "nvp_var100",
            "neg_mse",
            "latent",
            "manifold",
            "neg_log_volume",
        ]
        for dataset in sorted(mflow_cmp.dataset.unique()):
            sub = mflow_cmp[mflow_cmp.dataset == dataset].copy()
            sub["order"] = (
                sub["method"].map({m: i for i, m in enumerate(order)}).fillna(99)
            )
            for r in sub.sort_values("order").itertuples():
                lines.append(
                    f"| {dataset} | {r.method} | {r.repro_macro_mean:.6f} | "
                    f"{getattr(r, 'archive_macro_mean', float('nan')):.6f} | "
                    f"{getattr(r, 'macro_diff', float('nan')):+.6f} | "
                    f"{r.repro_pooled_mean:.6f} | "
                    f"{getattr(r, 'archive_pooled_mean', float('nan')):.6f} |"
                )
    lines.append("")

    if not by_class.empty:
        lines.append("### M-flow 相对 Real NVP 高斯 σ²=0.1 的逐类改善")
        lines.append("")
        lines.append(
            "| 数据集 | 负类 | 复现对比均值 | 复现改善种子 | 复现体积修正增益 | 归档对比均值 | 归档改善种子 |"
        )
        lines.append("|---|---|---:|---:|---:|---:|---:|")
        for dataset in sorted(by_class.dataset.unique()):
            arch_cls = archive_by_class_contrast(dataset)
            for r in by_class[by_class.dataset == dataset].itertuples():
                arch = arch_cls.get(r.negative, {})
                lines.append(
                    f"| {dataset} | {r.negative} | {r.contrast_mean:+.6f} | "
                    f"{int(r.improved)}/3 | {r.volume_gain_mean:+.6f} | "
                    f"{arch.get('delta_mean', float('nan')):+.6f} | "
                    f"{arch.get('improved', 0)}/3 |"
                )
        lines.append("")

    lines.append("## 复现说明与差异来源")
    lines.append("")
    lines.append(
        "- 训练协议、类别与输出指标按归档文档实现；公开归档没有训练工程代码，"
        "耦合网络内部层数/初始化、M-flow 内层结构和数据划分的具体随机数消费方式"
        "依文字描述重建，见 `scripts/verify/image-ood/image_flows.py` 顶部注释。"
    )
    lines.append(
        "- 单次运行的数值与归档不会逐位一致；本报告重点核对方向与量级"
        "（弱噪声与强噪声的符号、拟合与排序的背离、M-flow 的提升大小与逐类分布）。"
    )
    lines.append(
        "- 每个数据集只有一个正类、一次固定划分和三个种子；九个负类共享模型与正类样本，"
        "27 项比较不是独立重复。"
    )
    lines.append("")
    return "\n".join(lines)


_ARCHIVE_COND_CACHE: pd.DataFrame | None = None


def load_archive_conditions_valid() -> pd.DataFrame:
    global _ARCHIVE_COND_CACHE
    if _ARCHIVE_COND_CACHE is None:
        _ARCHIVE_COND_CACHE = load_archive_conditions()
    return _ARCHIVE_COND_CACHE


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repro-root", type=Path, default=DEFAULT_REPRO_ROOT)
    parser.add_argument("--summary-dir", type=Path, default=None)
    args = parser.parse_args()
    repro_root = Path(args.repro_root)
    summary_dir = Path(args.summary_dir) if args.summary_dir else repro_root / "summary"
    summary_dir.mkdir(parents=True, exist_ok=True)

    nvp = load_nvp_runs(repro_root)
    mflow = load_mflow_runs(repro_root)
    conditions = build_conditions(nvp)
    archive_conditions = load_archive_conditions()
    mflow_summary = build_mflow_summary(nvp, mflow)
    by_class = build_by_class(nvp, mflow)
    cond_cmp = compare_archive_conditions(conditions, archive_conditions)
    mflow_cmp = compare_archive_mflow(mflow_summary)

    conditions.to_csv(summary_dir / "conditions.csv", index=False)
    mflow_summary.to_csv(summary_dir / "mflow_summary.csv", index=False)
    by_class.to_csv(summary_dir / "mflow_by_class.csv", index=False)
    cond_cmp.to_csv(summary_dir / "archive_conditions_comparison.csv", index=False)
    mflow_cmp.to_csv(summary_dir / "archive_mflow_comparison.csv", index=False)
    report = build_report(
        nvp, mflow, conditions, mflow_summary, by_class, cond_cmp, mflow_cmp
    )
    (summary_dir / "report.md").write_text(report, encoding="utf-8")
    print(
        f"wrote summaries to {summary_dir}: nvp_runs={len(nvp)} "
        f"mflow_runs={len(mflow)} conditions={len(conditions)}"
    )


if __name__ == "__main__":
    main()

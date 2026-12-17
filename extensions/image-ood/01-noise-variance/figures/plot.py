"""Render the two supplementary figures using the I01 tables."""

import csv
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap

OUT = Path(__file__).resolve().parent
INK, MUTED = "#142e47", "#486177"


def read(name):
    with (OUT.parent / "results" / name).open(encoding="utf-8-sig", newline="") as f:
        return [r for r in csv.DictReader(f) if r["dataset"] == "cifar10"]


def fit_vs_ranking():
    lookup = {(r["noise"], float(r["variance"])): r for r in read("conditions.csv")}
    rows = [lookup[k] for k in (("gaussian", 0.1), ("uniform", 0.1), ("gaussian", 1))]
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.6))
    fig.subplots_adjust(left=0.13, right=0.94, wspace=0.15, top=0.69, bottom=0.23)
    fig.text(
        0.032,
        0.875,
        "汽车类的验证损失降低时，检测排序也可能变差",
        color=INK,
        weight="bold",
        size=17,
    )
    fig.text(
        0.032,
        0.786,
        "CIFAR-10   /   每个点是加噪后相对同种子无噪声组的差值",
        color=MUTED,
    )
    panels = [
        ("delta_val_nll", "验证 NLL / 维的变化（越低越好）", (-5, 2)),
        ("delta_macro", "宏平均 AUROC 的变化（越高越好）", (-2.5, 0.5)),
    ]
    for ax, (metric, title, limits) in zip(axes, panels, strict=True):
        ax.axvline(0, color="#899bad", lw=1.4)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#e4eaef")
        ax.set_title(title, loc="left", color=INK, weight="bold", fontsize=12, pad=13)
        ax.spines[:].set_visible(False)
        ax.set_ylim(-0.55, 2.55)
        ax.set_yticks(
            [2, 1, 0],
            ["高斯 0.1", "均匀 0.1", "高斯 1"] if ax is axes[0] else ["", "", ""],
        )
        ax.tick_params(length=0, pad=8, colors=MUTED)
        ax.set_xlim(*limits)
        ax.set_xlabel("差值 × 1,000", labelpad=8, color=MUTED)
        for seed, (color, marker) in enumerate(
            [("#006f71", "o"), ("#bf5326", "s"), ("#5159aa", "^")]
        ):
            x = [float(r[f"{metric}_s{seed}"]) * 1000 for r in rows]
            ax.scatter(
                x,
                [y + 0.17 * (1 - seed) for y in (2, 1, 0)],
                color=color,
                s=60,
                marker=marker,
                label=f"种子 {seed}",
            )
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="upper right",
        bbox_to_anchor=(0.975, 0.965),
        ncol=3,
        frameon=False,
        handletextpad=0.3,
        columnspacing=1,
    )
    fig.savefig(OUT / "fit-vs-ranking.png", dpi=150)
    plt.close(fig)


def class_changes():
    names = {
        "deer": "鹿",
        "frog": "青蛙",
        "bird": "鸟",
        "horse": "马",
        "dog": "狗",
        "cat": "猫",
        "airplane": "飞机",
        "ship": "船",
        "truck": "卡车",
    }
    levels = [0.1, 1, 10, 100]
    lookup = {
        (r["negative"], float(r["variance"])): float(r["delta_mean"])
        for r in read("class_changes.csv")
        if r["noise"] == "gaussian"
    }
    labels = sorted(names, key=lambda k: lookup[k, 100])
    values = [[lookup[k, v] for v in levels] for k in labels]
    fig, ax = plt.subplots(figsize=(10, 6.1))
    fig.subplots_adjust(top=0.75, left=0.11, right=0.96, bottom=0.1)
    fig.text(
        0.04,
        0.902,
        "汽车与其余九类的 AUROC 如何变化？",
        color=INK,
        size=18,
        weight="bold",
    )
    fig.text(
        0.04,
        0.83,
        "同种子减去无噪声基线，再对三个种子取平均。颜色越深，下降越多。",
        color=MUTED,
    )
    scale = LinearSegmentedColormap.from_list("teal", ["#005257", "#71b4b0", "#f0f6f5"])
    ax.imshow(values, aspect="auto", cmap=scale, vmin=-0.085, vmax=0)
    ax.set_yticks(range(9), [names[k] for k in labels])
    ax.set_xticks(range(4), [f"方差 {x}" for x in levels])
    ax.xaxis.tick_top()
    ax.tick_params(length=0, pad=8, colors=INK)
    ax.spines[:].set_visible(False)
    for i, row in enumerate(values):
        for j, value in enumerate(row):
            ax.text(
                j,
                i,
                f"{value:+.6f}",
                ha="center",
                va="center",
                color="white" if value < -0.049 else INK,
                fontsize=11,
            )
    fig.text(
        0.04,
        0.025,
        "CIFAR-10   /   行按方差 100 时的平均降幅排序，负值表示汽车类的排序下降。",
        color=MUTED,
        size=10,
    )
    fig.savefig(OUT / "class-deltas.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    fonts = {f.name for f in font_manager.fontManager.ttflist}
    font = next(
        (
            x
            for x in ["Microsoft YaHei", "Noto Sans CJK SC", "SimHei", "PingFang SC"]
            if x in fonts
        ),
        None,
    )
    if not font:
        raise SystemExit("Install a supported CJK font to render these figures.")
    mpl.rcParams.update(
        {"font.family": font, "axes.unicode_minus": False, "font.size": 11}
    )
    fit_vs_ranking()
    class_changes()

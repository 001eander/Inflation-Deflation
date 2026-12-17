"""Redraw the I02 figures from the archived condition table."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import NullLocator

HERE = Path(__file__).resolve().parent
INK = "#162f46"
GRAY = "#4f677c"
COLORS = ("#a6471e", "#006e73")
LABELS = ("CIFAR-10 汽车", "SVHN 数字 1")


def panel(ax, x, xticks, title):
    ax.set_xscale("log")
    ax.set_xlim(min(x) / 1.17, max(x) * 1.20)
    ax.set_xticks(xticks, [f"{v:g}" for v in xticks])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_title(title, loc="left", pad=15, color=INK, weight="bold", fontsize=13)
    ax.grid(axis="y", color="#e1eaef")
    ax.axhline(0, color="#7790a2", ls="--", lw=1)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=6, colors=GRAY)
    ax.set_xlabel("高斯噪声方差 σ²（对数刻度）", color=GRAY, labelpad=11)


def draw(rows, metric):
    auc = metric == "delta_macro"
    fig, axes = plt.subplots(1, 2, figsize=(13.4, 5.7))
    fig.subplots_adjust(left=0.066, right=0.963, bottom=0.225, top=0.71, wspace=0.24)
    fig.text(
        0.031,
        0.891,
        "加噪后，汽车与数字 1 的检测表现走向不同"
        if auc
        else "目标类拟合在中低方差下较好，强噪声使验证损失升高",
        color=INK,
        weight="bold",
        fontsize=18,
    )
    fig.text(
        0.032,
        0.809,
        (
            "宏平均 AUROC 变化 × 1,000   /   正值表示检测改善"
            if auc
            else "每维验证 NLL 变化   /   负值表示拟合改善"
        )
        + "   /   各种子先减去自身无噪声基线，再取平均",
        color=GRAY,
        fontsize=11,
    )
    for i, ax in enumerate(axes):
        limit = 100 if not i else (0.2 if auc else 2)
        x = [float(r["variance"]) for r in rows[0] if float(r["variance"]) <= limit]
        panel(
            ax,
            x,
            [0.01, 0.1, 1, 10, 100] if not i else x,
            "全部 13 个加噪档位"
            if not i
            else ("极弱噪声区间放大" if auc else "低方差区间放大"),
        )
        for j, series in enumerate(rows):
            data = [r for r in series if float(r["variance"]) <= limit]
            scale = 1000 if auc else 1
            y = [float(r[metric + "_mean"]) * scale for r in data]
            for seed in range(3):
                ax.scatter(
                    x,
                    [float(r[metric + f"_s{seed}"]) * scale for r in data],
                    s=19,
                    color=COLORS[j],
                    alpha=0.32,
                    linewidths=0,
                    zorder=2,
                )
            ax.plot(
                x,
                y,
                marker=("s", "o")[j],
                color=COLORS[j],
                lw=2,
                ms=5,
                label=LABELS[j],
                zorder=3,
            )
        ax.margins(y=0.12)
    if auc:
        for ax, index, xytext, j in [
            (axes[0], -1, (11, 15.1), 1),
            (axes[0], -1, (8, -41.5), 0),
            (axes[1], 0, (0.011, -0.21), 0),
        ]:
            row = rows[j][index]
            value = 1000 * float(row["delta_macro_mean"])
            ax.annotate(
                f"{value:+.3f}".replace("-", "−"),
                (float(row["variance"]), value),
                xytext=xytext,
                color=COLORS[j],
                weight="bold",
                arrowprops={"arrowstyle": "-", "color": COLORS[j], "lw": 1},
            )
        axes[0].axvspan(5, 10, color=COLORS[1], alpha=0.055)
        axes[0].annotate(
            "5 到 10 近乎持平",
            (7, 4.75),
            xytext=(0.36, 10.5),
            color=COLORS[1],
            arrowprops={"arrowstyle": "-", "color": COLORS[1]},
        )
    else:
        for j, pos in enumerate([(0.25, 0.014), (0.11, -0.019)]):
            row = min(rows[j], key=lambda r: float(r["val_nll_mean"]))
            v, y = float(row["variance"]), float(row["delta_val_nll_mean"])
            axes[1].annotate(
                f"均值最低  σ² = {v:g}",
                (v, y),
                xytext=pos,
                color=COLORS[j],
                arrowprops={"arrowstyle": "-", "color": COLORS[j]},
            )
    axes[0].legend(
        loc="lower left" if auc else "upper left",
        frameon=False,
        labelcolor=INK,
        fontsize=11,
    )
    fig.text(
        0.032,
        0.038,
        "浅色点为三个训练种子，实线连接实测均值。虚线为无噪声基线。右图单独缩放纵轴。",
        color=GRAY,
        fontsize=10,
    )
    fig.savefig(HERE / ("ranking.png" if auc else "fit.png"), dpi=150)
    plt.close(fig)


def main():
    fonts = {f.name for f in font_manager.fontManager.ttflist}
    family = next(
        x
        for x in ("Microsoft YaHei", "Noto Sans CJK SC", "SimHei", "PingFang SC")
        if x in fonts
    )
    plt.rcParams.update(
        {"font.family": family, "axes.unicode_minus": False, "font.size": 10}
    )
    with (HERE.parent / "results/conditions.csv").open(
        encoding="utf-8-sig", newline=""
    ) as f:
        table = list(csv.DictReader(f))
    rows = [
        [r for r in table if r["dataset"] == ds and r["noise"] == "gaussian"]
        for ds in ("cifar10", "svhn")
    ]
    for metric in ("delta_macro", "delta_val_nll"):
        draw(rows, metric)


if __name__ == "__main__":
    main()

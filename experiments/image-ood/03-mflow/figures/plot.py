"""I03 charts from public CSVs. No data downloads, scoring or training."""

import csv
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import FuncFormatter

HERE = Path(__file__).resolve().parent
INK, GRAY, GRID = "#153048", "#486178", "#dbe5ea"
BLUE, GREEN, ORANGE = "#425ea2", "#006e71", "#b34820"
DS = ("cifar10", "svhn")
TITLES = ("CIFAR-10  /  汽车", "SVHN  /  数字 1")
CLASSES = (
    ["飞机", "鸟", "猫", "鹿", "狗", "青蛙", "马", "船", "卡车"],
    list("023456789"),
)
KEYS = "023456789"


def rows(file):
    with (HERE.parent / "results" / file).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def panels(title, note, h=5.65):
    fig, axes = plt.subplots(1, 2, figsize=(13.4, h))
    fig.subplots_adjust(left=0.125, bottom=0.16, top=0.715, right=0.96, wspace=0.42)
    fig.text(0.035, 0.892, title, fontsize=18, weight="bold", color=INK)
    fig.text(0.036, 0.808, note, color=GRAY, fontsize=11)
    for ax, name in zip(axes, TITLES):
        ax.set_title(name, loc="left", fontsize=13, color=INK, weight="bold", pad=12)
        ax.spines[:].set_visible(False)
        ax.set_axisbelow(True)
        ax.tick_params(length=0, colors=GRAY, pad=7)
        ax.grid(axis="x", color=GRID)
    return fig, axes


def finish(fig, filename, footer):
    fig.text(0.036, 0.028, footer, color=GRAY, fontsize=10)
    fig.savefig(HERE / filename, dpi=150)
    plt.close(fig)


def comparison(summary):
    fig, axes = panels(
        "流形似然在两个任务上都高于主对照",
        "宏平均 AUROC   /   大点为三个种子的均值，细线连接最小值与最大值，虚线标出 0.5",
    )
    methods = ["nvp_var0", "nvp_var0.1", "nvp_var100", "neg_mse", "latent", "manifold"]
    labels = ["无噪声", "高斯 0.1", "高斯 100", "负重构误差", "潜空间似然", "流形似然"]
    for ds, ax in zip(DS, axes):
        ax.set_xlim(0.31, 0.806)
        ax.set_xticks([0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75])
        ax.set_ylim(5.5, -0.5)
        ax.set_yticks(range(6), labels)
        ax.axhline(2.5, color=GRID)
        ax.axvline(0.5, color=GRAY, ls="--", lw=1)
        for i, key in enumerate(methods):
            r = summary[ds, key]
            v = float(r["macro_mean"])
            pts = [float(r[f"s{s}"]) for s in range(3)]
            color = BLUE if i == 1 else GREEN if i == 5 else "#718598"
            ax.plot([min(pts), max(pts)], [i, i], lw=2, color=color, marker="|", ms=9)
            ax.scatter(v, i, s=85, color=color, zorder=3, edgecolor="white")
            ax.text(
                max(pts) + 0.016, i, f"{v:.4f}", color=color, va="center", weight="bold"
            )
    finish(
        fig,
        "comparison.png",
        "前三行为 Real NVP，后面三行来自同一批 M-flow 模型。蓝色为方差 0.1 的主对照，绿色为投影后的流形似然。",
    )


def classes():
    lookup = {
        (r["dataset"], r["method"], int(r["seed"])): r for r in rows("matched.csv")
    }
    fig, axes = panels(
        "平均提升掩盖了汽车与部分负类的排序退步",
        "流形似然减去方差 0.1 的 Real NVP   /   横轴为 AUROC 差值，两图共用刻度",
        6.2,
    )
    for i, (ds, ax) in enumerate(zip(DS, axes)):
        ax.set_yticks(range(9), CLASSES[i])
        ax.set_ylim(8.7, -0.7)
        ax.set_xlim(-0.35, 0.295)
        ax.set_xticks([-0.3, -0.2, -0.1, 0, 0.1, 0.2])
        ax.xaxis.set_major_formatter(
            FuncFormatter(lambda v, _: f"{v:+.1f}" if v else "0")
        )
        ax.axvline(0, color=GRAY, lw=1)
        for j, k in enumerate(KEYS):
            delta = [
                float(lookup[ds, "manifold", s][k])
                - float(lookup[ds, "nvp_var0.1", s][k])
                for s in range(3)
            ]
            v = mean(delta)
            c = GREEN if v > 0 else ORANGE
            ax.barh(j, v, height=0.55, color=c, alpha=0.28)
            ax.scatter(delta, [j - 0.13, j, j + 0.13], s=22, color=c, zorder=3)
            pos = max(delta + [v]) + 0.012 if v > 0 else min(delta + [v]) - 0.012
            ax.text(
                pos,
                j,
                f"{v:+.3f}",
                ha="left" if v > 0 else "right",
                color=c,
                va="center",
                fontsize=9,
            )
    finish(
        fig,
        "by-class.png",
        "横条为均值，圆点从上到下对应种子 0、1、2。绿色表示平均提升，橙色表示平均下降。每一列的九个负类共享同一个正类。",
    )


def geometry(summary):
    fig, axes = panels(
        "单看体积项与计算完整似然，排序结果不同",
        "同一批模型的宏平均 AUROC   /   细线连接同一种子的两项预设分数，右侧单列事后探索",
    )
    for ds, ax in zip(DS, axes):
        ax.set_ylim(0.32, 0.78)
        ax.set_xlim(-0.52, 2.52)
        ax.set_xticks([0, 1, 2], ["潜空间似然", "流形似然", "仅体积修正项"])
        ax.grid(False)
        ax.grid(axis="y", color=GRID)
        ax.axvspan(1.53, 2.52, color="#fff1df", alpha=0.8)
        ax.axhline(0.5, color=GRAY, ls="--", lw=1)
        data = [summary[ds, m] for m in ("latent", "manifold", "neg_log_volume")]
        for s in range(3):
            # Only the first two scores form the planned comparison.
            ax.plot(
                [0, 1],
                [float(r[f"s{s}"]) for r in data[:2]],
                color="#a6bbc5",
                lw=1.5,
                zorder=2,
            )
        for j, r in enumerate(data):
            pts = [float(r[f"s{s}"]) for s in range(3)]
            c = (BLUE, GREEN, ORANGE)[j]
            ax.scatter([j] * 3, pts, s=28, color=c, zorder=3)
            ax.text(
                j,
                max(pts) + 0.024,
                f"{float(r['macro_mean']):.4f}",
                ha="center",
                color=c,
                weight="bold",
                fontsize=12,
            )
    finish(
        fig,
        "geometry.png",
        "数值为三种子均值，虚线为 0.5。仅使用体积修正项的分数依赖所选坐标，不能当作独立的流形概率密度。",
    )


if __name__ == "__main__":
    fonts = {f.name for f in font_manager.fontManager.ttflist}
    font = next(
        f
        for f in ("Microsoft YaHei", "Noto Sans CJK SC", "PingFang SC", "SimHei")
        if f in fonts
    )
    plt.rcParams.update(
        {"font.family": font, "axes.unicode_minus": False, "font.size": 10}
    )
    summary = {(r["dataset"], r["method"]): r for r in rows("summary.csv")}
    comparison(summary)
    classes()
    geometry(summary)

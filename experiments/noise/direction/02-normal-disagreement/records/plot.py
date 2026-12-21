"""Plot D05 test-set diagnostics using the frozen calibration choice."""

import argparse
import csv
import json
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
os.environ.setdefault("MPLCONFIGDIR", str(HERE / ".mpl"))

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import NullLocator


def read_data():
    protocol = json.loads((HERE / "protocol.json").read_text(encoding="utf-8-sig"))
    sizes = protocol["sizes"]
    thresholds = protocol["thresholds_deg"]
    results = HERE.parent / "results"
    selected = int(
        json.loads((HERE / "selection.json").read_text(encoding="utf-8-sig"))[
            "selected_deg"
        ]
    )
    if selected not in thresholds:
        raise ValueError("Calibration choice not among the specified thresholds")
    rows = {}
    with (results / "summary.csv").open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            if row["split"] != "test":
                continue
            key = (int(row["size"]), row["method"], int(float(row["threshold"] or 0)))
            if key in rows:
                raise ValueError(f"Duplicate test result {key}")
            rows[key] = row
    for size in [0, *sizes]:
        for t in thresholds:
            a, d = rows[size, "angle", t], rows[size, "distance", t]
            for field in ("flags", "base_severe", "queries"):
                if a[field] != d[field]:
                    raise ValueError(f"Control mismatch for {size}, {t}, {field}")
    return rows, sizes, thresholds, selected, protocol["severe_deg"]


STYLES = {
    "angle": {
        "label": "Angle",
        "color": "#1f4fa3",
        "marker": "o",
        "ls": "-",
        "ms": 4.3,
    },
    "distance": {
        "label": "Distance",
        "color": "#b23a2e",
        "marker": "s",
        "ls": "--",
        "mfc": "white",
        "ms": 7.2,
        "mew": 1.2,
    },
    "k20": {"label": r"$k=20$", "color": "#666666", "marker": "D", "ls": "-."},
    "k12": {"label": r"$k=12$", "color": "#666666", "marker": "x", "mew": 1.5},
    "k8": {
        "label": r"$k=8$",
        "color": "black",
        "marker": "o",
        "mfc": "white",
        "ls": "-",
    },
    "adaptive": {"label": "Adaptive", "color": "black", "marker": "^", "ls": ":"},
}


def panels():
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.65))
    fig.subplots_adjust(left=0.088, right=0.989, bottom=0.158, top=0.964, wspace=0.26)
    return fig, axes


def save(fig, name):
    folder = args.out
    folder.mkdir(exist_ok=True, parents=True)
    fig.savefig(
        folder / name, dpi=200, facecolor="white", bbox_inches="tight", pad_inches=0.08
    )
    plt.close(fig)


def plot_detection(rows, thresholds, selected, size=0):
    fig, axes = panels()
    for ax, field in zip(axes, ["recall", "precision"]):
        for method in ("angle", "distance"):
            y = [100 * float(rows[size, method, t][field]) for t in thresholds]
            ax.plot(
                thresholds, y, zorder=4 if method == "angle" else 3, **STYLES[method]
            )
        ax.set_xticks(thresholds)
        ax.get_xticklabels()[thresholds.index(selected)].set_fontweight("bold")
        ax.set_yticks(range(0, 101, 20))
        ax.set_ylim(0, 103)
        ax.set_xlabel("Disagreement threshold (°)")
        ax.set_ylabel(f"{field.capitalize()} (%)")
        if field == "recall":
            label = f"{size:,} reference points" if size else "All sizes pooled"
            ax.legend(
                loc="lower left", title=label, title_fontsize=8.5, alignment="left"
            )
        else:
            ax.legend(loc="upper left")
    save(fig, f"detection_{size}.png" if size else "detection.png")


def plot_size(rows, sizes, selected, severe_deg):
    fig, axes = panels()
    x = np.arange(len(sizes))
    methods = ["k20", "k12", "k8", "adaptive", "angle", "distance"]
    counts = []
    for method, dx in zip(methods, np.linspace(-0.28, 0.28, len(methods))):
        t = selected if method in ("angle", "distance") else 0
        series = [rows[n, method, t] for n in sizes]
        mean = [float(r["mean_deg"]) for r in series]
        severe = [int(r["severe"]) for r in series]
        counts.extend(severe)
        # Offset markers within each group to show all methods, even at zero.
        style = dict(STYLES[method], ls="none", ms=5.5)
        axes[0].plot(x + dx, mean, **style)
        axes[1].plot(x + dx, severe, **style)
    for ax in axes:
        ax.set_xticks(x, labels=[f"{n:,}" for n in sizes])
        ax.set_xlim(-0.45, x[-1] + 0.45)
        ax.set_xlabel("Reference points")
    axes[0].set_ylabel("Mean angular error (°)")
    axes[0].set_ylim(0, 20)
    axes[0].set_yticks([0, 4, 8, 12, 16, 20])
    axes[0].legend(loc="upper right", ncol=2, handlelength=1, columnspacing=1.2)
    ax = axes[1]
    ax.set_ylabel(f"Cases with error ≥ {severe_deg}°")
    # Show raw counts, spacing them according to log(1 + count), including zero.
    upper = np.log1p(max(counts)) * 1.06
    ticks = [0] + [10**j for j in range(10) if np.log1p(10**j) <= upper]
    ax.set_yscale("function", functions=(np.log1p, np.expm1))
    ax.set_yticks(ticks, labels=[f"{t:,}" for t in ticks])
    ax.yaxis.set_minor_locator(NullLocator())
    ax.set_ylim(np.expm1(-upper * 0.045), np.expm1(upper))
    save(fig, "reference_size.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.labelsize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 8.5,
            "axes.grid": False,
            "axes.linewidth": 0.8,
            "legend.frameon": False,
            "lines.linewidth": 1.5,
            "lines.markersize": 5,
        }
    )
    data, sizes, thresholds, selected, severe_deg = read_data()
    plot_detection(data, thresholds, selected)
    plot_detection(data, thresholds, selected, size=500)
    plot_size(data, sizes, selected, severe_deg)

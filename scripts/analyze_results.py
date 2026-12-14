#!/usr/bin/env python
"""Read-only analysis of the sphere/correlated reproduction runs.

The CLI scans the official result tree
    <results-root>/<dataset>/<latent>/<noise-type>/sig2_<sig2>_seed_<seed>/
and writes arrays, a run manifest, a Markdown comparison table and figures to
``outputs/analysis`` (or ``--output-dir``).  Nothing below the results root is
modified, so the analysis can be re-run at any time.

Official KS values (``KS_final.npy``) are aggregated per sigma^2 following the
official ``plotting/collect_KS_stats.py`` conventions: the curve shows the mean
and standard deviation over seeds, while the reported optimum is the single
smallest KS over all (sigma^2, seed) pairs.  sigma^2=0 is reported separately
and never enters the log-scaled curve.

``--midpoint`` additionally re-evaluates ``checkpoint_best.pt`` on a uniform
midpoint grid and computes the same four-slice KS.  That diagnostic avoids the
theta=0 pole column of the official endpoint grid; its products are written with
a ``_midpoint`` suffix and never replace the official ``KS_final.npy`` values.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import math
import platform
import re
import shlex
import subprocess
import sys
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Protocol

import matplotlib

matplotlib.use("Agg")

import numpy as np
from matplotlib import pyplot as plt

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# Official sigma grid (main_cluster.py and plotting/collect_KS_stats.py).
OFFICIAL_SIGMAS = (
    0.0,
    1e-09,
    5e-09,
    1e-08,
    5e-08,
    1e-07,
    5e-07,
    1e-06,
    5e-06,
    1e-05,
    5e-05,
    1e-04,
    5e-04,
    1e-03,
    5e-03,
    0.01,
    0.05,
    0.1,
    0.25,
    0.5,
    1.0,
    2.0,
    3.0,
    4.0,
    6.0,
    8.0,
    10.0,
)
METHOD_ORDER = ("nid", "iid", "fom")
METHOD_LABEL = {"nid": "NID", "iid": "IID", "fom": "FOM"}
NOISE_TO_METHOD = {"normal": "nid", "gaussian": "iid", "fom": "fom"}
# Paper Fig. 5, row 2 (sphere / correlated), verified against the 600 DPI page.
PAPER_KS = {"nid": 0.00231, "iid": 0.01257, "fom": 0.01127}
RUN_NAME_RE = re.compile(r"^sig2_(?P<sig2>.+?)_seed_(?P<seed>\d+)$")
LINEAR_LAYER_RE = re.compile(r"net\.\d+\.weight$")
STYLE = {
    "nid": {
        "label": "NID",
        "color": "#1f4fa3",
        "marker": "o",
        "linestyle": "-",
    },
    "iid": {
        "label": "IID",
        "color": "#b23a2e",
        "marker": "s",
        "linestyle": "--",
    },
}


class KsEntry(Protocol):
    """Minimal interface shared by official and midpoint result rows."""

    method: str
    sig2: float
    seed: int
    ks: float | None


@dataclass
class RunRecord:
    run_dir: Path
    dataset: str
    latent: str
    noise_type: str
    method: str
    sig2: float
    seed: int
    ks: float | None
    has_config: bool
    has_checkpoint: bool
    has_ks: bool
    has_density: bool
    density_shape: tuple[int, ...] | None
    density_finite: bool | None
    wall_seconds: float | None
    host: str
    gpu: str
    notes: list[str] = field(default_factory=list)

    @property
    def status(self) -> str:
        if not self.has_ks:
            return "missing_ks"
        if self.ks is None:
            return "invalid_ks"
        if not (
            self.has_config
            and self.has_checkpoint
            and self.has_density
            and self.density_finite
        ):
            return "partial"
        return "ok"


@dataclass
class MethodStats:
    method: str
    sigmas: np.ndarray
    mean: np.ndarray
    std: np.ndarray
    count: np.ndarray
    best: Any | None


@dataclass
class MidpointResult:
    run: RunRecord
    checkpoint: str
    step: int | None
    ks: float | None
    density_path: Path | None
    status: str
    notes: list[str] = field(default_factory=list)

    @property
    def run_dir(self) -> Path:
        return self.run.run_dir

    @property
    def method(self) -> str:
        return self.run.method

    @property
    def sig2(self) -> float:
        return self.run.sig2

    @property
    def seed(self) -> int:
        return self.run.seed


@dataclass
class SigmaBounds:
    """Official sigma^2 bounds for the sphere/correlated setting."""

    dataset: str
    latent: str
    n_samples: int
    seed: int
    lower_bound: float
    upper_bound: float
    mean_nearest_neighbor: float
    mean_prop_bound: float
    gauss_curvature_mean: float
    lower_formula: str
    upper_formula: str


SIGMA_BOUNDS_FILENAME = "sigma_bounds.json"
ANALYSIS_META_FILENAME = "analysis_meta.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--results-root",
        type=Path,
        default=REPO_ROOT / "outputs" / "sphere_correlated",
        help="root holding <dataset>/<latent>/<noise-type>/sig2_*_seed_* run dirs",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "outputs" / "analysis",
        help="directory for arrays, tables and figures",
    )
    parser.add_argument("--dataset", default="sphere")
    parser.add_argument("--latent", default="correlated")
    parser.add_argument(
        "--midpoint",
        action="store_true",
        help="also re-evaluate checkpoint_best.pt on a midpoint grid",
    )
    parser.add_argument(
        "--midpoint-precision",
        type=int,
        default=500,
        help="midpoint grid resolution per axis (official KS uses 500)",
    )
    parser.add_argument(
        "--checkpoint",
        default="checkpoint_best.pt",
        help="checkpoint filename used by --midpoint",
    )
    parser.add_argument(
        "--device",
        default="auto",
        help="torch device for --midpoint: auto, cpu or cuda:0",
    )
    parser.add_argument("--batch-size", type=int, default=200)
    parser.add_argument(
        "--torch-threads",
        type=int,
        default=4,
        help="CPU threads used by --midpoint inference",
    )
    parser.add_argument(
        "--bounds-samples",
        type=int,
        default=10000,
        help="target samples used by the official sigma^2 bounds (paper: 10^4)",
    )
    parser.add_argument(
        "--bounds-seed",
        type=int,
        default=0,
        help="fixed seed for the bounds sampling (analysis reproducibility)",
    )
    parser.add_argument(
        "--no-bounds",
        action="store_true",
        help="skip the official sigma^2 bounds and their vertical lines",
    )
    return parser.parse_args()


def load_scalar(path: Path) -> float:
    array = np.load(path)
    if array.size != 1:
        raise ValueError(f"expected one value, got shape {array.shape}")
    return float(array.reshape(()).item())


def read_walltime(run_dir: Path) -> dict[str, str]:
    path = run_dir / "walltime.txt"
    if not path.is_file():
        return {}
    values: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        key, sep, value = line.partition("=")
        if sep:
            values[key.strip()] = value.strip()
    return values


def load_run(
    run_dir: Path,
    dataset: str,
    latent: str,
    method: str,
    noise_type: str,
    sig2: float,
    seed: int,
) -> RunRecord:
    notes: list[str] = []

    ks_path = run_dir / "KS_final.npy"
    has_ks = ks_path.is_file() and ks_path.stat().st_size > 0
    ks: float | None = None
    if has_ks:
        try:
            ks = load_scalar(ks_path)
        except Exception as exc:  # noqa: BLE001 - surface the real load failure
            notes.append(f"KS_final.npy unreadable: {exc}")
        else:
            if not np.isfinite(ks):
                notes.append(f"KS is not finite: {ks}")
                ks = None
    else:
        notes.append("missing KS_final.npy")

    density_path = run_dir / "density_flow.npy"
    has_density = density_path.is_file() and density_path.stat().st_size > 0
    density_shape: tuple[int, ...] | None = None
    density_finite: bool | None = None
    if has_density:
        try:
            density = np.load(density_path)
        except Exception as exc:  # noqa: BLE001
            notes.append(f"density_flow.npy unreadable: {exc}")
        else:
            density_shape = tuple(int(size) for size in density.shape)
            density_finite = bool(np.all(np.isfinite(density)))
            if not density_finite:
                notes.append("density_flow.npy contains NaN/Inf")
    else:
        notes.append("missing density_flow.npy")

    has_config = (run_dir / "config.txt").is_file()
    if not has_config:
        notes.append("missing config.txt")
    has_checkpoint = (run_dir / "checkpoint_best.pt").is_file()
    if not has_checkpoint:
        notes.append("missing checkpoint_best.pt")

    walltime = read_walltime(run_dir)
    wall_seconds: float | None = None
    raw_wall = walltime.get("wall_seconds")
    if raw_wall is not None:
        try:
            wall_seconds = float(raw_wall)
        except ValueError:
            notes.append(f"unparseable wall_seconds: {raw_wall}")

    return RunRecord(
        run_dir=run_dir,
        dataset=dataset,
        latent=latent,
        noise_type=noise_type,
        method=method,
        sig2=sig2,
        seed=seed,
        ks=ks,
        has_config=has_config,
        has_checkpoint=has_checkpoint,
        has_ks=has_ks,
        has_density=has_density,
        density_shape=density_shape,
        density_finite=density_finite,
        wall_seconds=wall_seconds,
        host=walltime.get("host", ""),
        gpu=walltime.get("cuda_visible_devices", ""),
        notes=notes,
    )


def scan_runs(results_root: Path, dataset: str, latent: str) -> list[RunRecord]:
    base = results_root / dataset / latent
    if not base.is_dir():
        raise SystemExit(f"results directory not found: {base}")

    runs: list[RunRecord] = []
    for noise_dir in sorted(path for path in base.iterdir() if path.is_dir()):
        method = NOISE_TO_METHOD.get(noise_dir.name.lower())
        if method is None:
            print(
                f"warning: ignoring unknown noise type directory {noise_dir}",
                file=sys.stderr,
            )
            continue
        for run_dir in sorted(path for path in noise_dir.iterdir() if path.is_dir()):
            match = RUN_NAME_RE.fullmatch(run_dir.name)
            if match is None:
                continue
            try:
                sig2 = float(match.group("sig2"))
                seed = int(match.group("seed"))
            except ValueError:
                print(
                    f"warning: unparseable run directory name {run_dir}",
                    file=sys.stderr,
                )
                continue
            runs.append(
                load_run(run_dir, dataset, latent, method, noise_dir.name, sig2, seed)
            )
    return runs


def _sigma_index(value: float, sigmas: np.ndarray) -> int | None:
    for index, sigma in enumerate(sigmas):
        if value == sigma or math.isclose(value, sigma, rel_tol=1e-12, abs_tol=0.0):
            return index
    return None


def aggregate_method(entries: Sequence[KsEntry], method: str) -> MethodStats:
    """Aggregate one method per official sigma^2, keeping NaN for missing runs."""
    sigmas = np.asarray(OFFICIAL_SIGMAS, dtype=float)
    mean = np.full(sigmas.shape, np.nan)
    std = np.full(sigmas.shape, np.nan)
    count = np.zeros(sigmas.shape, dtype=int)

    candidates = [
        entry
        for entry in entries
        if entry.method == method and entry.ks is not None and np.isfinite(entry.ks)
    ]

    buckets: list[list[float]] = [[] for _ in sigmas]
    on_grid: list[KsEntry] = []
    off_list: list[KsEntry] = []
    for entry in candidates:
        index = _sigma_index(entry.sig2, sigmas)
        if index is None:
            off_list.append(entry)
            continue
        buckets[index].append(float(entry.ks))
        on_grid.append(entry)

    best = (
        min(on_grid, key=lambda entry: (entry.ks, entry.sig2, entry.seed))
        if on_grid
        else None
    )

    for index, values in enumerate(buckets):
        if values:
            mean[index] = float(np.mean(values))
            std[index] = float(np.std(values))
            count[index] = len(values)

    if off_list:
        values = ", ".join(f"{entry.sig2:g}" for entry in off_list)
        print(
            f"warning: {METHOD_LABEL[method]} sigma^2 outside the official grid: "
            f"{values} (manifest only, excluded from curves and optima)",
            file=sys.stderr,
        )

    return MethodStats(
        method=method, sigmas=sigmas, mean=mean, std=std, count=count, best=best
    )


def star_array(stats: MethodStats) -> np.ndarray:
    if stats.best is None:
        return np.array([np.nan, np.nan], dtype=float)
    return np.array([stats.best.sig2, stats.best.ks], dtype=float)


def compute_sigma_bounds(
    dataset: str, latent: str, n_samples: int, seed: int
) -> SigmaBounds | None:
    """Reproduce the official sigma^2 bounds (paper section 3.3).

    * upper bound: sample ``n_samples`` target points, evaluate the
      proposition-7 bound and the Gauss-curvature bound at each point, take the
      element-wise minimum, then average (official
      ``generate_sigma_bounds.py`` / ``plotting/latent_density_all_in_two.py``).
    * lower bound: average Euclidean nearest-neighbour distance of the samples
      in data space, squared and divided by three, matching the official
      plotting convention.
    """
    if dataset != "sphere":
        print(
            f"warning: sigma^2 bounds are only implemented for the sphere "
            f"(requested {dataset!r}); skipping",
            file=sys.stderr,
        )
        return None
    if n_samples < 2:
        raise SystemExit("--bounds-samples must be at least 2")

    from scipy.spatial import cKDTree

    from datasets import SphereSimulator

    simulator = SphereSimulator(
        kappa=6.0,
        epsilon=0.0,
        latent_distribution=latent,
        noise_type="normal",
    )
    rng_state = np.random.get_state()
    try:
        np.random.seed(seed)
        theta, phi = simulator._draw_z(n_samples)
    finally:
        np.random.set_state(rng_state)

    prop_bound = np.abs(simulator.calculate_sigma_bound(theta, phi))
    curvature = np.asarray(simulator.calculate_gauss_curvature(theta, phi), dtype=float)
    if np.mean(curvature) > 0:
        upper_values = np.minimum(prop_bound, 1.0 / np.abs(curvature))
    else:
        upper_values = prop_bound
    upper_bound = float(np.mean(upper_values))

    data = simulator._transform_z_to_x(theta, phi, mode="test")
    tree = cKDTree(np.asarray(data))
    distances, _indices = tree.query(np.asarray(data), k=2)
    mean_nn = float(np.mean(distances[:, 1]))
    lower_bound = float(mean_nn**2 / 3.0)

    return SigmaBounds(
        dataset=dataset,
        latent=latent,
        n_samples=n_samples,
        seed=seed,
        lower_bound=lower_bound,
        upper_bound=upper_bound,
        mean_nearest_neighbor=mean_nn,
        mean_prop_bound=float(np.mean(prop_bound)),
        gauss_curvature_mean=float(np.mean(curvature)),
        lower_formula="(mean nearest-neighbour distance)^2 / 3",
        upper_formula="mean(min(|sigma2_prop|, 1/|sigma2_gauss|))",
    )


def write_sigma_bounds(output_dir: Path, bounds: SigmaBounds) -> Path:
    path = output_dir / SIGMA_BOUNDS_FILENAME
    path.write_text(
        json.dumps(asdict(bounds), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return path


def load_sigma_bounds(output_dir: Path) -> SigmaBounds | None:
    path = output_dir / SIGMA_BOUNDS_FILENAME
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        return SigmaBounds(**payload)
    except (OSError, TypeError, ValueError) as exc:
        print(f"warning: cannot read {path}: {exc}", file=sys.stderr)
        return None


def bounds_table_lines(bounds: SigmaBounds | None) -> list[str]:
    lines = [
        "## σ² 理论界（官方 bounds 逻辑）",
        "",
    ]
    if bounds is None:
        lines.extend(["- 未计算（`--no-bounds` 或非 sphere 数据集）。", ""])
        return lines
    lines.extend(
        [
            f"- 目标分布样本数：{bounds.n_samples}，固定 seed {bounds.seed}",
            (
                f"- 下界公式：`{bounds.lower_formula}`；"
                f"平均最近邻距离 = {bounds.mean_nearest_neighbor:.6g}"
            ),
            (
                f"- 上界公式：`{bounds.upper_formula}`；"
                f"平均 Prop. 7 界 = {bounds.mean_prop_bound:.6g}，"
                f"高斯曲率均值 = {bounds.gauss_curvature_mean:.6g}"
            ),
            "",
            "| 项目 | σ² |",
            "| --- | ---: |",
            f"| 下界 σ²_LB | {bounds.lower_bound:.6g} |",
            f"| 上界 σ²_UB | {bounds.upper_bound:.6g} |",
            "",
        ]
    )
    return lines


def best_sigma_in_bounds(stats: MethodStats, bounds: SigmaBounds | None) -> str:
    if stats.best is None or bounds is None or stats.method == "fom":
        return "n/a"
    inside = bounds.lower_bound <= stats.best.sig2 <= bounds.upper_bound
    return "是" if inside else "否"


def relative_run_dir(run: Any, results_root: Path) -> str:
    try:
        return str(run.run_dir.relative_to(results_root))
    except ValueError:
        return str(run.run_dir)


def write_arrays(
    output_dir: Path, stats_by_method: dict[str, MethodStats], suffix: str = ""
) -> None:
    np.save(output_dir / f"sigmas{suffix}.npy", np.asarray(OFFICIAL_SIGMAS))
    for method, name in (("nid", "normal"), ("iid", "gaussian")):
        stats = stats_by_method[method]
        np.save(output_dir / f"KS_{name}_mean{suffix}.npy", stats.mean)
        np.save(output_dir / f"KS_{name}_std{suffix}.npy", stats.std)
        np.save(output_dir / f"KS_{name}_count{suffix}.npy", stats.count)
        np.save(output_dir / f"stars_{name}{suffix}.npy", star_array(stats))
    np.save(output_dir / f"stars_fom{suffix}.npy", star_array(stats_by_method["fom"]))


def _write_csv(path: Path, fieldnames: Sequence[str], rows: Sequence[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=fieldnames, lineterminator="\n", extrasaction="ignore"
        )
        writer.writeheader()
        writer.writerows(rows)


def manifest_rows(
    runs: Sequence[RunRecord], results_root: Path
) -> list[dict[str, Any]]:
    rows = []
    for run in runs:
        shape = run.density_shape
        rows.append(
            {
                "run_dir": relative_run_dir(run, results_root),
                "dataset": run.dataset,
                "latent": run.latent,
                "method": run.method,
                "noise_type": run.noise_type,
                "sig2": f"{run.sig2:g}",
                "seed": run.seed,
                "status": run.status,
                "ks": "" if run.ks is None else f"{run.ks:.12g}",
                "density_rows": "" if shape is None else shape[0],
                "density_cols": "" if shape is None else shape[1],
                "has_config": int(run.has_config),
                "has_checkpoint_best": int(run.has_checkpoint),
                "has_ks_final": int(run.has_ks),
                "has_density_flow": int(run.has_density),
                "wall_seconds": (
                    "" if run.wall_seconds is None else f"{run.wall_seconds:g}"
                ),
                "host": run.host,
                "gpu": run.gpu,
                "notes": "; ".join(run.notes),
            }
        )
    return rows


MANIFEST_FIELDS = (
    "run_dir",
    "dataset",
    "latent",
    "method",
    "noise_type",
    "sig2",
    "seed",
    "status",
    "ks",
    "density_rows",
    "density_cols",
    "has_config",
    "has_checkpoint_best",
    "has_ks_final",
    "has_density_flow",
    "wall_seconds",
    "host",
    "gpu",
    "notes",
)


def _run_sort_key(run: Any) -> tuple:
    method_rank = METHOD_ORDER.index(run.method) if run.method in METHOD_ORDER else 99
    return (method_rank, run.sig2, run.seed, str(run.run_dir))


def write_manifest(
    output_dir: Path, runs: Sequence[RunRecord], results_root: Path
) -> Path:
    path = output_dir / "run_manifest.csv"
    ordered = sorted(runs, key=_run_sort_key)
    _write_csv(path, MANIFEST_FIELDS, manifest_rows(ordered, results_root))
    return path


def fmt_sigma(value: float) -> str:
    return f"{value:g}"


def fmt_value(value: float | None, digits: int = 6) -> str:
    if value is None or not np.isfinite(value):
        return "n/a"
    return f"{value:.{digits}g}"


def best_table_lines(
    stats_by_method: dict[str, MethodStats],
    results_root: Path,
    title: str,
    bounds: SigmaBounds | None = None,
) -> list[str]:
    lines = [
        f"## {title}",
        "",
        (
            "| 方法 | 最优 σ² | 最优 KS | seed | run_dir | 论文值 | KS/论文 | "
            "论文 2× 内 | σ² 在理论界内 |"
        ),
        "| --- | ---: | ---: | ---: | --- | ---: | ---: | :---: | :---: |",
    ]
    for method in METHOD_ORDER:
        stats = stats_by_method[method]
        best = stats.best
        paper = PAPER_KS[method]
        if best is None:
            lines.append(
                f"| {METHOD_LABEL[method]} | n/a | n/a | n/a | n/a | {paper:g} | "
                "n/a | n/a | n/a |"
            )
            continue
        ratio = best.ks / paper
        within = "是" if best.ks <= 2.0 * paper else "否"
        in_bounds = best_sigma_in_bounds(stats, bounds)
        lines.append(
            f"| {METHOD_LABEL[method]} | {fmt_sigma(best.sig2)} | "
            f"{fmt_value(best.ks)} | {best.seed} | "
            f"`{relative_run_dir(best, results_root)}` | {paper:g} | "
            f"{ratio:.2f}× | {within} | {in_bounds} |"
        )
    lines.append("")
    return lines


def curve_table_lines(
    stats_by_method: dict[str, MethodStats], sampling_label: str
) -> list[str]:
    lines = [
        f"## KS–σ²（{sampling_label}）",
        "",
        "σ² > 0；缺失的 σ² 显示为 n/a。单 seed 时标准差为 0。",
        "",
        "| σ² | NID 均值 | NID 标准差 | n | IID 均值 | IID 标准差 | n |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    nid = stats_by_method["nid"]
    iid = stats_by_method["iid"]
    any_row = False
    for index, sigma in enumerate(OFFICIAL_SIGMAS):
        if sigma <= 0:
            continue
        if nid.count[index] == 0 and iid.count[index] == 0:
            continue
        any_row = True
        lines.append(
            f"| {fmt_sigma(sigma)} | {fmt_value(nid.mean[index])} | "
            f"{fmt_value(nid.std[index])} | {nid.count[index]} | "
            f"{fmt_value(iid.mean[index])} | {fmt_value(iid.std[index])} | "
            f"{iid.count[index]} |"
        )
    if not any_row:
        lines.append("| n/a | n/a | n/a | 0 | n/a | n/a | 0 |")
    lines.append("")
    return lines


def zero_sigma_table_lines(entries: Sequence[Any], results_root: Path) -> list[str]:
    lines = [
        "## σ²=0 对照（不进入 log 轴曲线）",
        "",
        "| 方法 | KS | seed | run_dir |",
        "| --- | ---: | ---: | --- |",
    ]
    rows = [
        entry
        for entry in entries
        if entry.sig2 == 0.0 and entry.method in ("nid", "iid") and entry.ks is not None
    ]
    rows.sort(key=_run_sort_key)
    if not rows:
        lines.append("| n/a | n/a | n/a | 无 σ²=0 run |")
    for entry in rows:
        lines.append(
            f"| {METHOD_LABEL[entry.method]} | {fmt_value(entry.ks)} | "
            f"{entry.seed} | `{relative_run_dir(entry, results_root)}` |"
        )
    lines.append("")
    return lines


def fom_table_lines(entries: Sequence[Any], results_root: Path) -> list[str]:
    lines = [
        "## FOM 基线",
        "",
        "| seed | KS | run_dir |",
        "| ---: | ---: | --- |",
    ]
    rows = [
        entry for entry in entries if entry.method == "fom" and entry.ks is not None
    ]
    rows.sort(key=_run_sort_key)
    if not rows:
        lines.append("| n/a | n/a | 无 FOM run |")
    for entry in rows:
        lines.append(
            f"| {entry.seed} | {fmt_value(entry.ks)} | "
            f"`{relative_run_dir(entry, results_root)}` |"
        )
    lines.append("")
    return lines


def manifest_summary_lines(
    entries: Sequence[Any], results_root: Path, *, midpoint: bool = False
) -> list[str]:
    counts: dict[str, int] = {}
    for entry in entries:
        counts[entry.status] = counts.get(entry.status, 0) + 1
    title = "midpoint manifest 摘要" if midpoint else "run manifest 摘要"
    lines = [
        f"## {title}",
        "",
        f"- 总 run 数：{len(entries)}",
    ]
    known = (
        "ok",
        "partial",
        "missing_ks",
        "invalid_ks",
        "missing_checkpoint",
        "failed",
    )
    statuses = [status for status in known if status in counts]
    statuses += sorted(set(counts) - set(statuses))
    for status in statuses:
        lines.append(f"- {status}：{counts.get(status, 0)}")
    lines.append("")
    abnormal = [entry for entry in entries if entry.status != "ok"]
    if abnormal:
        lines.extend(
            [
                "| run_dir | status | 说明 |",
                "| --- | --- | --- |",
            ]
        )
        for entry in sorted(abnormal, key=_run_sort_key):
            notes = "; ".join(entry.notes) if entry.notes else "-"
            lines.append(
                f"| `{relative_run_dir(entry, results_root)}` | "
                f"{entry.status} | {notes} |"
            )
    elif midpoint:
        lines.append("所有 midpoint 评估成功。")
    else:
        lines.append("所有 run 的四项官方产物齐全。")
    lines.append("")
    return lines


def write_comparison(
    output_dir: Path,
    entries: Sequence[Any],
    stats_by_method: dict[str, MethodStats],
    results_root: Path,
    *,
    midpoint: bool = False,
    precision: int | None = None,
    bounds: SigmaBounds | None = None,
) -> Path:
    filename = "comparison_midpoint.md" if midpoint else "comparison.md"
    lines = ["# Sphere / correlated 分析对照表", ""]
    if midpoint:
        lines.extend(
            [
                (
                    f"- 采样方式：{precision}×{precision} 中点网格"
                    "（诊断值，不替代官方 `KS_final.npy`）"
                ),
                "- 目标密度积分域：完整角域；保留 deflation 系数，不做重新归一化。",
            ]
        )
    else:
        lines.extend(
            [
                "- 采样方式：官方 500×500 端点网格（`KS_final.npy`）",
            ]
        )
    lines.extend(
        [
            f"- 结果根：`{results_root}`",
            "- 方法：NID = `normal`，IID = `gaussian`，FOM = 独立入口",
            "- 论文值：NID 0.00231、IID 0.01257、FOM 0.01127",
            "",
        ]
    )
    lines.extend(
        best_table_lines(stats_by_method, results_root, "最优结果", bounds=bounds)
    )
    lines.extend(bounds_table_lines(bounds))
    sampling_label = "中点网格" if midpoint else "官方端点网格"
    lines.extend(curve_table_lines(stats_by_method, sampling_label))
    lines.extend(zero_sigma_table_lines(entries, results_root))
    lines.extend(fom_table_lines(entries, results_root))
    lines.extend(manifest_summary_lines(entries, results_root, midpoint=midpoint))
    notes = [
        "## 说明",
        "",
        (
            "- 最优值按官方 `plotting/collect_KS_stats.py` 口径：在所有 "
            "seed × σ² 的单个 KS 中取最小值；曲线按 σ² 聚合均值/标准差。"
        ),
        "- 单 seed 时标准差为 0。",
        "- σ²=0 不进入 log 轴曲线，只在上表和 manifest 中报告。",
        (
            "- σ² 理论界按官方逻辑在目标分布样本上估计（论文使用 10^4 个样本）："
            "下界为平均最近邻距离平方除以 3，上界为平均 "
            "min(|σ²_Prop|, 1/|σ²_Gauss|)。"
        ),
    ]
    if midpoint:
        notes.append(
            "- 本表是 `checkpoint_best.pt` 在中点网格上的诊断结果，不替代官方 "
            "`KS_final.npy`；中点网格避免 θ=0 极点列被矩形权重整列计入。"
        )
    else:
        notes.append(
            "- 官方端点网格对 NID/IID 存在 θ=0 极点列下界（pilot 诊断约 "
            "0.008017）；需要同网格对照时使用 `--midpoint`。"
        )
    notes.append("")
    lines.extend(notes)
    path = output_dir / filename
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def target_grid(dataset: str, latent: str, n_pts: int = 500) -> tuple:
    from plotting.utils import make_grid

    latent_axes, _latent_mesh, _data, target, _dx, _dy = make_grid(
        n_pts, dataset, latent
    )
    return latent_axes, target


def _set_sphere_axes(ax: plt.Axes, show_y: bool) -> None:
    ax.set_xticks([0.0, 2.0 * np.pi])
    ax.set_xticklabels(["0", r"$2\pi$"])
    ax.set_xlabel(r"$u_1$")
    if show_y:
        ax.set_yticks([0.0, np.pi])
        ax.set_yticklabels(["0", r"$\pi$"])
        ax.set_ylabel(r"$u_2$")
    else:
        ax.set_yticks([])


def draw_target_panel(
    ax: plt.Axes, latent_axes: Sequence[np.ndarray], target: np.ndarray
):
    # The official paper figures use the jet colormap; reproduction fidelity
    # takes priority over a generic sequential palette here.
    phi, theta = latent_axes
    ax.pcolormesh(phi, theta, target, cmap="jet", shading="nearest")
    ax.set_title(r"$\pi_u(u)$")
    _set_sphere_axes(ax, show_y=True)


def draw_density_panel(
    ax: plt.Axes,
    latent_axes: Sequence[np.ndarray],
    density: np.ndarray,
    title: str,
    dataset: str,
    *,
    show_y: bool,
) -> None:
    # Sphere runs save density_flow as (phi, theta); the official plotting
    # script transposes it before drawing, so do the same here.
    phi, theta = latent_axes
    values = density.T if dataset == "sphere" else density
    if values.shape != (len(theta), len(phi)):
        raise ValueError(
            f"density shape {values.shape} does not match the latent grid "
            f"({len(theta)}, {len(phi)})"
        )
    ax.pcolormesh(phi, theta, values, cmap="jet", shading="nearest")
    ax.set_title(title)
    _set_sphere_axes(ax, show_y=show_y)


def draw_ks_panel(
    ax: plt.Axes,
    stats_by_method: dict[str, MethodStats],
    bounds: SigmaBounds | None = None,
) -> None:
    x_values: list[float] = []
    y_values: list[float] = []
    plotted = False

    for method in ("nid", "iid"):
        stats = stats_by_method[method]
        positive = stats.sigmas > 0
        mask = positive & np.isfinite(stats.mean)
        if not np.any(mask):
            continue
        x = stats.sigmas[mask]
        y = stats.mean[mask]
        error = np.nan_to_num(stats.std[mask], nan=0.0)
        style = STYLE[method]
        ax.plot(
            x,
            y,
            label=style["label"],
            color=style["color"],
            marker=style["marker"],
            linestyle=style["linestyle"],
            linewidth=1.8,
            markersize=5,
        )
        if np.any(error > 0):
            ax.fill_between(
                x, y - error, y + error, color=style["color"], alpha=0.18, linewidth=0
            )
        x_values.extend(float(value) for value in x)
        y_values.extend(float(value) for value in y + error)
        plotted = True

    fom_best = stats_by_method["fom"].best
    if fom_best is not None:
        ax.axhline(
            fom_best.ks,
            color="black",
            linestyle=":",
            linewidth=1.5,
            label="FOM",
        )
        y_values.append(float(fom_best.ks))
        plotted = True

    ax.set_xscale("log")
    if x_values:
        low = min(x_values) / 3.0
        high = max(x_values) * 3.0
    else:
        low, high = 2e-09, 10.0
    ax.set_xlim(low, high)

    ymax = max(y_values) if y_values else 0.0
    if ymax > 0.8:
        upper = 1.1
    elif ymax > 0.0:
        upper = ymax * 1.15
    else:
        upper = 0.05
    ax.set_ylim(0.0, upper)
    if bounds is not None:
        ax.axvline(
            bounds.lower_bound,
            color="black",
            linestyle="--",
            linewidth=1.2,
            label=r"$\sigma^2$ bounds",
        )
        ax.axvline(
            bounds.upper_bound,
            color="black",
            linestyle="--",
            linewidth=1.2,
        )
        plotted = True

    ax.set_xlabel(r"$\sigma^2$")
    ax.set_ylabel("KS")
    if plotted:
        ax.legend(frameon=False, loc="best")


def write_figures(
    output_dir: Path,
    stats_by_method: dict[str, MethodStats],
    latent_axes: Sequence[np.ndarray],
    target: np.ndarray,
    density_info: tuple[np.ndarray, str] | None,
    dataset: str,
    suffix: str = "",
    bounds: SigmaBounds | None = None,
    density_axes: Sequence[np.ndarray] | None = None,
) -> list[Path]:
    written: list[Path] = []
    figsize = (5.4, 4.8)

    fig, ax = plt.subplots(figsize=figsize)
    draw_target_panel(ax, latent_axes, target)
    path = output_dir / f"target_latent_density{suffix}.png"
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    written.append(path)

    if density_info is not None:
        density, title = density_info
        fig, ax = plt.subplots(figsize=figsize)
        draw_density_panel(
            ax,
            density_axes if density_axes is not None else latent_axes,
            density,
            title,
            dataset,
            show_y=True,
        )
        path = output_dir / f"optimal_nid_density{suffix}.png"
        fig.savefig(path, dpi=200, bbox_inches="tight")
        plt.close(fig)
        written.append(path)

    fig, ax = plt.subplots(figsize=(6.4, 4.8))
    draw_ks_panel(ax, stats_by_method, bounds=bounds)
    path = output_dir / f"ks_vs_sigma2{suffix}.png"
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    written.append(path)

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8), constrained_layout=True)
    draw_target_panel(axes[0], latent_axes, target)
    if density_info is not None:
        density, title = density_info
        draw_density_panel(
            axes[1],
            density_axes if density_axes is not None else latent_axes,
            density,
            title,
            dataset,
            show_y=False,
        )
    else:
        axes[1].text(0.5, 0.5, "no NID density", ha="center", va="center", fontsize=12)
        axes[1].set_xticks([])
        axes[1].set_yticks([])
    draw_ks_panel(axes[2], stats_by_method, bounds=bounds)
    path = output_dir / f"reproduction_panel{suffix}.png"
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    written.append(path)

    return written


def compute_ks_in_2d(diff: np.ndarray, dx: float, dy: float) -> float:
    """Four-slice KS, equivalent to main_cluster.calculate_KS_in_2d.

    Prefix sums reproduce the four nested rectangle sums in double precision:
    ``diff[0:i, 0:j]``, ``diff[0:i, j:]``, ``diff[i:, 0:j]`` and
    ``diff[i:, j:]`` for i, j = 0..n-1.
    """
    values = np.asarray(diff, dtype=np.float64)
    prefix = np.pad(values.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    a = prefix[:-1, :-1]
    b = prefix[:-1, -1:] - a
    c = prefix[-1:, :-1] - a
    e = prefix[-1, -1] - a - b - c
    return float(
        max(np.abs(a).max(), np.abs(b).max(), np.abs(c).max(), np.abs(e).max())
        * dx
        * dy
    )


def midpoint_axes(
    precision: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    u = (np.arange(precision) + 0.5) / precision
    theta_axis = np.pi * u
    phi_axis = 2.0 * np.pi * u
    theta_mesh, phi_mesh = np.meshgrid(theta_axis, phi_axis)
    return theta_axis, phi_axis, theta_mesh, phi_mesh


def resolve_device(torch: Any, name: str) -> Any:
    if name == "auto":
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA requested but torch.cuda.is_available() is False")
    return device


def load_bnaf(
    torch: Any, bnaf: Any, path: Path, device: Any
) -> tuple[Any, int | None, int]:
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    state = checkpoint["state_dict"]
    data_dim = int(state["base_dist_mean"].numel())
    hidden_dim = int(state["net.0.weight"].shape[0])
    n_hidden = sum(1 for key in state if LINEAR_LAYER_RE.fullmatch(key)) - 2
    if n_hidden < 1:
        raise ValueError("could not infer the number of hidden layers")
    model = bnaf(data_dim, n_hidden, hidden_dim)
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    return model, checkpoint.get("step"), data_dim


def model_log_prob(
    torch: Any,
    model: Any,
    points: np.ndarray,
    device: Any,
    batch_size: int,
) -> np.ndarray:
    outputs: list[np.ndarray] = []
    with torch.inference_mode():
        for start in range(0, points.shape[0], batch_size):
            batch = np.ascontiguousarray(
                points[start : start + batch_size], dtype=np.float32
            )
            tensor = torch.from_numpy(batch).to(device)
            z, logdet = model(tensor)
            values = (model.base_dist.log_prob(z) + logdet).sum(dim=1)
            outputs.append(values.double().cpu().numpy())
    return np.concatenate(outputs)


def midpoint_density_and_ks(
    torch: Any,
    model: Any,
    run: RunRecord,
    simulator: Any,
    theta_mesh: np.ndarray,
    phi_mesh: np.ndarray,
    precision: int,
    device: Any,
    batch_size: int,
) -> tuple[np.ndarray, float]:
    if run.method in ("nid", "iid"):
        points = simulator._transform_z_to_x(
            theta_mesh.ravel(), phi_mesh.ravel(), mode="test"
        )
    elif run.method == "fom":
        points = np.stack([theta_mesh.ravel(), phi_mesh.ravel()], axis=1)
    else:
        raise ValueError(f"unsupported method: {run.method}")

    log_prob = model_log_prob(torch, model, np.asarray(points), device, batch_size)
    if run.method in ("nid", "iid"):
        if run.sig2 > 0:
            density = np.exp(log_prob + 0.5 * np.log(2.0 * np.pi * run.sig2)).reshape(
                precision, precision
            ) * np.abs(np.sin(theta_mesh))
        else:
            density = np.zeros_like(theta_mesh, dtype=float)
    else:
        density = np.exp(log_prob).reshape(precision, precision)

    estimate = np.asarray(density, dtype=np.float64)
    target = simulator._density([theta_mesh, phi_mesh])
    d_theta = np.pi / precision
    d_phi = 2.0 * np.pi / precision
    ks = compute_ks_in_2d(estimate - target, d_theta, d_phi)
    return estimate, ks


def evaluate_midpoints(
    runs: Sequence[RunRecord], args: argparse.Namespace, output_dir: Path
) -> list[MidpointResult]:
    import torch

    from datasets import SphereSimulator
    from models import BlockNeuralAutoregressiveFlow as BNAF

    device = resolve_device(torch, args.device)
    torch.set_num_threads(max(1, args.torch_threads))

    precision = args.midpoint_precision
    _theta_axis, _phi_axis, theta_mesh, phi_mesh = midpoint_axes(precision)
    simulator = SphereSimulator(latent_distribution=args.latent, noise_type="normal")

    results: list[MidpointResult] = []
    for run in sorted(runs, key=_run_sort_key):
        if run.method not in METHOD_ORDER:
            continue
        checkpoint_path = run.run_dir / args.checkpoint
        if not checkpoint_path.is_file():
            results.append(
                MidpointResult(
                    run=run,
                    checkpoint=args.checkpoint,
                    step=None,
                    ks=None,
                    density_path=None,
                    status="missing_checkpoint",
                    notes=[f"missing {args.checkpoint}"],
                )
            )
            continue

        try:
            model, step, data_dim = load_bnaf(torch, BNAF, checkpoint_path, device)
            expected_dim = 2 if run.method == "fom" else 3
            if data_dim != expected_dim:
                raise ValueError(
                    f"checkpoint data_dim={data_dim}, expected {expected_dim} "
                    f"for {run.method}"
                )
            density, ks = midpoint_density_and_ks(
                torch,
                model,
                run,
                simulator,
                theta_mesh,
                phi_mesh,
                precision,
                device,
                args.batch_size,
            )
        except Exception as exc:  # noqa: BLE001 - keep evaluating other runs
            print(
                f"warning: midpoint evaluation failed for {run.run_dir}: {exc}",
                file=sys.stderr,
            )
            results.append(
                MidpointResult(
                    run=run,
                    checkpoint=args.checkpoint,
                    step=None,
                    ks=None,
                    density_path=None,
                    status="failed",
                    notes=[str(exc)],
                )
            )
            continue

        density_path = (
            output_dir / "midpoint_density" / run.noise_type / f"{run.run_dir.name}.npy"
        )
        density_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(density_path, density.astype(np.float32))
        results.append(
            MidpointResult(
                run=run,
                checkpoint=args.checkpoint,
                step=step,
                ks=ks,
                density_path=density_path,
                status="ok",
            )
        )
        print(
            f"midpoint {METHOD_LABEL[run.method]} sigma^2={run.sig2:g} "
            f"seed={run.seed}: KS={ks:.6g}",
            flush=True,
        )

    return results


def write_midpoint_manifest(
    output_dir: Path,
    results: Sequence[MidpointResult],
    results_root: Path,
    precision: int,
) -> Path:
    rows = []
    for result in sorted(results, key=lambda item: _run_sort_key(item.run)):
        rows.append(
            {
                "run_dir": relative_run_dir(result.run, results_root),
                "method": result.method,
                "noise_type": result.run.noise_type,
                "sig2": f"{result.sig2:g}",
                "seed": result.seed,
                "status": result.status,
                "precision": precision,
                "checkpoint": result.checkpoint,
                "checkpoint_step": "" if result.step is None else result.step,
                "ks": "" if result.ks is None else f"{result.ks:.12g}",
                "density_file": (
                    ""
                    if result.density_path is None
                    else str(result.density_path.relative_to(output_dir))
                ),
                "notes": "; ".join(result.notes),
            }
        )
    fields = (
        "run_dir",
        "method",
        "noise_type",
        "sig2",
        "seed",
        "status",
        "precision",
        "checkpoint",
        "checkpoint_step",
        "ks",
        "density_file",
        "notes",
    )
    path = output_dir / "midpoint_manifest.csv"
    _write_csv(path, fields, rows)
    return path


def write_midpoint_comparison(
    output_dir: Path,
    results: Sequence[MidpointResult],
    stats_by_method: dict[str, MethodStats],
    results_root: Path,
    precision: int,
    bounds: SigmaBounds | None = None,
) -> Path:
    return write_comparison(
        output_dir,
        results,
        stats_by_method,
        results_root,
        midpoint=True,
        precision=precision,
        bounds=bounds,
    )


def print_summary(
    runs: Sequence[RunRecord],
    stats_by_method: dict[str, MethodStats],
    output_dir: Path,
) -> None:
    status_counts: dict[str, int] = {}
    for run in runs:
        status_counts[run.status] = status_counts.get(run.status, 0) + 1
    status_text = ", ".join(
        f"{key}={value}" for key, value in sorted(status_counts.items())
    )
    print(f"scanned {len(runs)} run(s): {status_text or 'none'}")
    for method in METHOD_ORDER:
        best = stats_by_method[method].best
        if best is None:
            print(f"{METHOD_LABEL[method]}: no usable KS")
        else:
            print(
                f"{METHOD_LABEL[method]}: best sigma^2={best.sig2:g} "
                f"KS={best.ks:.6g} seed={best.seed}"
            )
    print(f"outputs: {output_dir}")


def _git_output(*args: str) -> str:
    try:
        return subprocess.check_output(
            ["git", *args],
            cwd=REPO_ROOT,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return ""


def package_version(name: str) -> str:
    try:
        from importlib.metadata import version

        return version(name)
    except Exception:  # noqa: BLE001 - metadata is best effort
        return "unknown"


def best_summary(stats_by_method: dict[str, MethodStats]) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    for method, stats in stats_by_method.items():
        best = stats.best
        summary[method] = (
            None
            if best is None
            else {
                "sig2": float(best.sig2),
                "ks": float(best.ks),
                "seed": int(best.seed),
            }
        )
    return summary


def write_analysis_meta(
    args: argparse.Namespace,
    runs: Sequence[RunRecord],
    official_stats: dict[str, MethodStats],
    bounds: SigmaBounds | None,
    bounds_path: Path | None,
    midpoint_stats: dict[str, MethodStats] | None,
) -> Path:
    status_counts: dict[str, int] = {}
    for run in runs:
        status_counts[run.status] = status_counts.get(run.status, 0) + 1
    meta = {
        "generated_at": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        "command": shlex.join([sys.executable, *sys.argv]),
        "argv": [str(value) for value in sys.argv],
        "cwd": str(Path.cwd()),
        "git": {
            "commit": _git_output("rev-parse", "HEAD"),
            "branch": _git_output("rev-parse", "--abbrev-ref", "HEAD"),
            "dirty": bool(_git_output("status", "--porcelain")),
        },
        "environment": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "numpy": package_version("numpy"),
            "matplotlib": package_version("matplotlib"),
            "scipy": package_version("scipy"),
            "torch": package_version("torch"),
        },
        "results_root": str(args.results_root),
        "output_dir": str(args.output_dir),
        "dataset": args.dataset,
        "latent": args.latent,
        "midpoint": bool(args.midpoint),
        "midpoint_precision": args.midpoint_precision,
        "device": args.device,
        "bounds": None if bounds is None else asdict(bounds),
        "bounds_file": None if bounds_path is None else str(bounds_path),
        "run_count": len(runs),
        "run_status_counts": status_counts,
        "official_best": best_summary(official_stats),
        "midpoint_best": (
            None if midpoint_stats is None else best_summary(midpoint_stats)
        ),
    }
    path = args.output_dir / ANALYSIS_META_FILENAME
    path.write_text(
        json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return path


def main() -> int:
    args = parse_args()
    if args.midpoint_precision < 2:
        raise SystemExit("--midpoint-precision must be at least 2")

    runs = scan_runs(args.results_root, args.dataset, args.latent)
    if not runs:
        print(
            f"warning: no runs found under "
            f"{args.results_root / args.dataset / args.latent}",
            file=sys.stderr,
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    stats_by_method = {
        method: aggregate_method(runs, method) for method in METHOD_ORDER
    }

    bounds: SigmaBounds | None = None
    bounds_path: Path | None = None
    if not args.no_bounds:
        try:
            bounds = compute_sigma_bounds(
                args.dataset, args.latent, args.bounds_samples, args.bounds_seed
            )
        except Exception as exc:  # noqa: BLE001 - analysis output still works
            print(f"warning: cannot compute sigma^2 bounds: {exc}", file=sys.stderr)
        if bounds is not None:
            bounds_path = write_sigma_bounds(args.output_dir, bounds)
            print(
                f"sigma^2 bounds: lower={bounds.lower_bound:.6g} "
                f"upper={bounds.upper_bound:.6g}"
            )

    write_arrays(args.output_dir, stats_by_method)
    manifest_path = write_manifest(args.output_dir, runs, args.results_root)
    comparison_path = write_comparison(
        args.output_dir,
        runs,
        stats_by_method,
        args.results_root,
        bounds=bounds,
    )

    try:
        latent_axes, target = target_grid(args.dataset, args.latent)
    except Exception as exc:  # noqa: BLE001 - the curve and tables still work
        print(f"warning: cannot build the target grid: {exc}", file=sys.stderr)
        latent_axes, target = None, None

    if latent_axes is not None and target is not None:
        best_nid = stats_by_method["nid"].best
        density_info = None
        if best_nid is not None and best_nid.has_density and best_nid.density_finite:
            density = np.load(best_nid.run_dir / "density_flow.npy")
            density_info = (
                density,
                rf"NID $\sigma^2={best_nid.sig2:g}$",
            )
        else:
            print(
                "warning: no usable NID density_flow.npy for the heatmap",
                file=sys.stderr,
            )
        write_figures(
            args.output_dir,
            stats_by_method,
            latent_axes,
            target,
            density_info,
            args.dataset,
            bounds=bounds,
        )

    midpoint_stats: dict[str, MethodStats] | None = None
    if args.midpoint:
        midpoint_results = evaluate_midpoints(runs, args, args.output_dir)
        midpoint_stats = {
            method: aggregate_method(midpoint_results, method)
            for method in METHOD_ORDER
        }
        write_arrays(args.output_dir, midpoint_stats, suffix="_midpoint")
        midpoint_manifest = write_midpoint_manifest(
            args.output_dir,
            midpoint_results,
            args.results_root,
            args.midpoint_precision,
        )
        midpoint_comparison = write_midpoint_comparison(
            args.output_dir,
            midpoint_results,
            midpoint_stats,
            args.results_root,
            args.midpoint_precision,
            bounds=bounds,
        )

        if latent_axes is not None and target is not None:
            best_nid = midpoint_stats["nid"].best
            density_info = None
            if best_nid is not None and best_nid.density_path is not None:
                density_info = (
                    np.load(best_nid.density_path),
                    rf"NID (midpoint) $\sigma^2={best_nid.sig2:g}$",
                )
            theta_axis, phi_axis, _tm, _pm = midpoint_axes(args.midpoint_precision)
            write_figures(
                args.output_dir,
                midpoint_stats,
                latent_axes,
                target,
                density_info,
                args.dataset,
                suffix="_midpoint",
                bounds=bounds,
                density_axes=[phi_axis, theta_axis],
            )
        print(f"midpoint manifest: {midpoint_manifest}")
        print(f"midpoint comparison: {midpoint_comparison}")

    meta_path = write_analysis_meta(
        args, runs, stats_by_method, bounds, bounds_path, midpoint_stats
    )
    print_summary(runs, stats_by_method, args.output_dir)
    print(f"manifest: {manifest_path}")
    print(f"comparison: {comparison_path}")
    print(f"meta: {meta_path}")
    return 0 if runs else 1


if __name__ == "__main__":
    sys.exit(main())

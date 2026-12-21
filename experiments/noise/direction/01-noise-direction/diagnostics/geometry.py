"""CPU replay of the 500-point local PCA diagnostics, without Flow weights.

Sampling order follows the correlated sphere simulator at
https://github.com/001eander/Inflation-Deflation/blob/f2158f86f798e49c88808a0043b069169e266661/datasets/sphere_simulator.py
"""

import csv
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree


def sample(rng, count):
    a, b, c = rng.multinomial(count, (1 / 3, 1 / 3, 1 / 3))
    pi = np.pi
    lon_a = rng.vonmises(0, 0, a) + pi
    colat_a = (rng.vonmises(0, 50, a) + pi) / 2
    colat_b = rng.vonmises(-pi, 6, b) / 2 + pi / 2
    lon_b = rng.vonmises(-pi / 2, 6, b) + pi
    colat_c = rng.vonmises(pi, 6, c) / 2 + pi / 2
    lon_c = rng.vonmises(pi / 2, 6, c) + pi
    theta = np.concatenate([colat_a, colat_b, colat_c])
    phi = np.concatenate([lon_a, lon_b, lon_c])
    return np.column_stack(
        [np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta)]
    )


def estimates(ref, query):
    """Choose k from the reference bank alone. True normals are only used in replay()."""
    tree = cKDTree(ref)
    radius = np.median(tree.query(ref, k=[13])[0])  # first match is the point itself
    for x in np.array_split(query, 40):
        distance, idx = tree.query(x, k=20)
        choice = np.where(
            distance[:, 19] <= radius, 20, np.where(distance[:, 11] <= radius, 12, 8)
        )
        axes = {}
        selected = np.empty_like(x)
        for k in (8, 12, 20):
            local = ref[idx[:, :k]]
            local -= local.mean(axis=1, keepdims=True)
            values, vectors = np.linalg.eigh(local.transpose(0, 2, 1) @ local)
            if np.any(values[:, 1] - values[:, 0] <= 1e-12 * values[:, 2]):
                raise ValueError("Degenerate neighborhood")
            axes[str(k)] = vectors[:, :, 0]
            selected[choice == k] = axes[str(k)][choice == k]
        axes["adaptive"] = selected
        yield x, axes, choice


def replay():
    with (
        Path(__file__)
        .with_name("adaptive_k_original.csv")
        .open(encoding="utf-8-sig", newline="") as f
    ):
        expected = {(int(r["seed"]), r["method"]): r for r in csv.DictReader(f)}
    rng = np.random.RandomState(3141592)
    query = np.vstack([sample(rng, 200) for _ in range(1000)])
    print("seed   method      mean_deg    p99_deg    count_ge45")
    for seed in (3, 4, 5):
        ref = sample(np.random.RandomState(seed + 200000), 500)
        angles = {method: [] for method in ("8", "12", "20", "adaptive")}
        chosen = []
        for x, axes, k in estimates(ref, query):
            chosen.append(k)
            for method, n in axes.items():
                cos = np.clip(np.abs((x * n).sum(axis=1)), 0.0, 1.0)
                angles[method].append(np.degrees(np.arccos(cos)))
        for method, batches in angles.items():
            angle = np.concatenate(batches)
            mean, p99, bad = angle.mean(), np.percentile(angle, 99), (angle >= 45).sum()
            print(f"{seed:4}   {method:>8}   {mean:10.5f} {p99:10.5f} {bad:10}")
            row = expected[seed, method]
            np.testing.assert_allclose(
                [mean, p99],
                [float(row["mean_deg"]), float(row["p99_deg"])],
                rtol=0,
                atol=1e-6,
            )
            if bad != int(row["count_ge45"]):
                raise ValueError("Number of large errors differs")
        if seed == 4:
            severe = np.concatenate(angles["20"]) >= 45
            print(
                "seed 4: selections where k=20 missed by at least 45 degrees",
                np.unique(np.concatenate(chosen)[severe], return_counts=True),
            )


if __name__ == "__main__":
    replay()

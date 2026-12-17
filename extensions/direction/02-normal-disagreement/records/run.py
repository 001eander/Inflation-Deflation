"""Reproduce the predeclared, CPU-only D05 benchmark. Use --out for a fresh run."""

import os

for key in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[key] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import argparse
import csv
import hashlib
import json
import math
import platform
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import scipy
from sampler import sample
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parent
P = json.loads((ROOT / "protocol.json").read_text(encoding="utf-8"))
SCREEN = ("flags", "tp", "fp", "fn", "tn")
COUNTS = ("queries", *SCREEN, "base_severe", "severe", "induced", "fixed", "improved")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def put_json(path, obj):
    path.write_text(
        json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


def put_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        out = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        out.writeheader()
        out.writerows(rows)


def acute(a, b):
    return np.degrees(np.arccos(np.clip(np.abs(np.sum(a * b, axis=1)), 0.0, 1.0)))


def infer(ref, x):
    tree = cKDTree(ref)
    distance, ids = tree.query(x, k=20, workers=1)
    assert np.all(np.diff(distance, axis=1) > 0)
    local = ref[ids]
    axes = {}
    for k in (8, 12, 20):
        pts = local[:, :k]
        centered = pts - pts.mean(axis=1, keepdims=True)
        vals, vecs = np.linalg.eigh(centered.transpose(0, 2, 1) @ centered)
        if not np.all(vals[:, 1] - vals[:, 0] > 1e-12 * vals[:, 2]):
            raise ArithmeticError("Unidentifiable plane")
        axes[k] = vecs[:, :, 0]
    radius = float(np.median(tree.query(ref, k=[13], workers=1)[0]))
    choice = np.where(
        distance[:, 19] <= radius, 20, np.where(distance[:, 11] <= radius, 12, 8)
    )
    delta = acute(axes[8], axes[20])
    order = np.argsort(-distance[:, -1], kind="stable")
    masks = {}
    for cutoff in P["thresholds_deg"]:
        a = delta > cutoff
        d = np.zeros(len(x), dtype=bool)
        d[order[: np.count_nonzero(a)]] = True
        masks["angle", cutoff] = a
        masks["distance", cutoff] = d
    return axes, choice, masks


def evaluate(job):
    split, size, bank, job_id = job
    rs = P["reference_seed_offset"] + job_id
    qs = P["query_seed_offset"] + job_id
    ref = sample(np.random.RandomState(rs), size)
    rng = np.random.RandomState(qs)
    batch = P["query_batch"]
    x = np.vstack([sample(rng, batch) for _ in range(P["queries_per_bank"] // batch)])
    assert len(x) == P["queries_per_bank"]
    axes, choice, masks = infer(ref, x)
    # The analytic sphere normal enters only after the full set of flags has been frozen.
    err = {k: acute(axis, x) for k, axis in axes.items()}
    original = err[20]
    severe0 = original >= P["severe_deg"]
    n = int(severe0.sum())
    out = []

    def score(method, e, threshold=0, flag=None):
        assert np.isfinite(e).all()
        detector = dict.fromkeys(SCREEN, None)
        bad = e >= P["severe_deg"]
        if flag is not None:
            nf = int(flag.sum())
            tp = int(np.sum(flag & severe0))
            detector = {
                "flags": nf,
                "tp": tp,
                "fp": nf - tp,
                "fn": n - tp,
                "tn": len(x) - nf - n + tp,
            }
        row = dict(
            split=split,
            size=size,
            bank=bank,
            ref_seed=rs,
            query_seed=qs,
            method=method,
            threshold=threshold,
            queries=len(x),
            **detector,
            base_severe=n,
            severe=int(bad.sum()),
            induced=int((bad & ~severe0).sum()),
            fixed=int((~bad & severe0).sum()),
            mean_deg=float(e.mean()),
            p99_deg=float(np.percentile(e, 99)),
            improved=int((e < original).sum()),
        )
        assert row["severe"] == n + row["induced"] - row["fixed"]
        out.append(row)

    for k in (8, 12, 20):
        score("k" + str(k), err[k])
    score(
        "adaptive",
        np.where(choice == 20, original, np.where(choice == 12, err[12], err[8])),
    )
    for (method, threshold), flag in masks.items():
        score(method, np.where(flag, err[8], original), threshold, flag)
    return out


def ratio(x, n):
    return x / n if n else None


def summarize(rows):
    groups = defaultdict(list)
    for r in rows:
        for size in (r["size"], 0):
            groups[(r["split"], size, r["method"], r["threshold"])].append(r)
    result = []
    for (split, size, method, threshold), g in sorted(groups.items()):
        n = len(g)
        r = {
            "split": split,
            "size": size,
            "method": method,
            "threshold": threshold,
            "banks": n,
        }
        r.update(
            {k: sum(a[k] for a in g) if g[0][k] is not None else None for k in COUNTS}
        )
        r.update(
            mean_deg=math.fsum(a["mean_deg"] for a in g) / n,
            p99_mean_deg=math.fsum(a["p99_deg"] for a in g) / n,
            recall=None,
            precision=None,
            fpr=None,
            flag_rate=None,
            affected_banks=sum(a["base_severe"] > 0 for a in g),
            severe_banks=sum(a["severe"] > 0 for a in g),
            banks_with_misses=None,
            bank_mean_recall=None,
            warnings_in_clean_banks=None,
        )
        if threshold:
            affected = [a for a in g if a["base_severe"]]
            r.update(
                recall=ratio(r["tp"], r["base_severe"]),
                precision=ratio(r["tp"], r["flags"]),
                fpr=ratio(r["fp"], r["queries"] - r["base_severe"]),
                flag_rate=r["flags"] / r["queries"],
                banks_with_misses=sum(a["fn"] > 0 for a in g),
                bank_mean_recall=ratio(
                    sum(a["tp"] / a["base_severe"] for a in affected), len(affected)
                ),
                warnings_in_clean_banks=sum(
                    a["flags"] > 0 and not a["base_severe"] for a in g
                ),
            )
        result.append(r)
    return result


def run(out, workers):
    out.mkdir(exist_ok=True, parents=True)
    if any(
        (out / name).exists()
        for name in ("protocol.json", "banks.csv", "selection.json")
    ):
        raise SystemExit("Archive exists. Use --out NEW_FOLDER for a fresh run.")
    time0 = time.perf_counter()
    (out / "protocol.json").write_bytes((ROOT / "protocol.json").read_bytes())
    sha = {f: digest(ROOT / f) for f in ("run.py", "protocol.json", "sampler.py")}
    print("D05 CPU", sha, flush=True)
    c, total = P["calibration_banks_per_size"], P["banks_per_size"]
    all_rows = []
    counts = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for split, interval in (("calibration", range(c)), ("test", range(c, total))):
            jobs = [
                (split, size, i, j * total + i)
                for j, size in enumerate(P["sizes"])
                for i in interval
            ]
            rows = []
            for num, items in enumerate(pool.map(evaluate, jobs), start=1):
                rows.extend(items)
                if num % 50 == 0:
                    print(
                        split,
                        num,
                        "/",
                        len(jobs),
                        "banks",
                        round(time.perf_counter() - time0, 1),
                        "s",
                        flush=True,
                    )
            put_csv(out / (split + ".csv"), rows)
            counts[split] = len(jobs) * P["queries_per_bank"]
            all_rows.extend(rows)
            if split == "calibration":
                pool_stats = [
                    r
                    for r in summarize(rows)
                    if not r["size"] and r["method"] == "angle"
                ]
                eligible = [
                    r["threshold"]
                    for r in pool_stats
                    if (r["recall"] or 0) >= P["target_recall"]
                ]
                chosen = max(eligible) if eligible else min(P["thresholds_deg"])
                selection = {
                    "selected_deg": chosen,
                    "eligible": eligible,
                    "recall_target": P["target_recall"],
                    "calibration_sha256": digest(out / "calibration.csv"),
                    "hashes": sha,
                    "calibration": [
                        {
                            k: r[k]
                            for k in (
                                "threshold",
                                "flags",
                                "tp",
                                "fn",
                                "precision",
                                "recall",
                            )
                        }
                        for r in pool_stats
                    ],
                }
                put_json(out / "selection.json", selection)
                print(
                    "Selected", chosen, "degrees. Test data not yet drawn.", flush=True
                )
                frozen = digest(out / "selection.json")
    assert digest(out / "selection.json") == frozen
    put_csv(out / "banks.csv", all_rows)
    sums = summarize(all_rows)
    put_csv(out / "summary.csv", sums)
    assert sum(counts.values()) == 8000000
    manifest = {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "backend": "CPU",
        "workers": workers,
        "elapsed_seconds": time.perf_counter() - time0,
        "counts": counts,
        "source": sha,
        "files": {
            f: digest(out / f)
            for f in (
                "protocol.json",
                "calibration.csv",
                "test.csv",
                "banks.csv",
                "summary.csv",
                "selection.json",
            )
        },
    }
    put_json(out / "manifest.json", manifest)
    print("Finished", counts, round(manifest["elapsed_seconds"], 2), "s", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "results")
    parser.add_argument("--workers", type=int, default=P["workers"])
    args = parser.parse_args()
    run(args.out.resolve(), args.workers)

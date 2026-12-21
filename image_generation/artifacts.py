"""Run directory layout, manifests and artifact auditing.

Every CLI run writes a self-describing directory:

    <run_dir>/
      config.json      # full configuration + config hash + lineage inputs
      manifest.json    # status, stage metadata, timings, host/GPU, shared IDs
      artifacts.json   # every output with sha256, size, dtype/shape
      walltime.txt     # key=value audit twin of the manifest

and, when a logs root is given, one row is appended to
``logs/jobs/<job_tag>/manifest.tsv``.
"""

from __future__ import annotations

import csv
import fcntl
import json
import os
import time
from collections.abc import Iterable
from pathlib import Path
from typing import Any, Self

import numpy as np

from . import SCHEMA_VERSION
from .common import (
    REPO_ROOT,
    atomic_write_json,
    atomic_write_text,
    config_hash,
    device_label,
    environment_info,
    git_commit,
    host_name,
    sha256_file,
    utc_now,
    write_key_values,
)

DEFAULT_OUTPUT_ROOT = REPO_ROOT / "outputs" / "diagnostics" / "image_generation"
DEFAULT_ANALYSIS_ROOT = REPO_ROOT / "outputs" / "analysis" / "image_generation"
DEFAULT_LOGS_ROOT = REPO_ROOT / "logs" / "jobs"
DEFAULT_LSF_ROOT = REPO_ROOT / "logs" / "lsf"

STATUS_OK = "ok"
STATUS_FAILED = "failed"
STATUS_NOT_EVALUABLE = "not_evaluable"
STATUS_SKIPPED = "skipped"
STATUS_INCOMPLETE = "incomplete"

MANIFEST_COLUMNS: tuple[str, ...] = (
    "job_tag",
    "worker",
    "run_id",
    "stage",
    "dataset",
    "D",
    "seed",
    "group",
    "inflation",
    "match_mode",
    "sig2_ref",
    "sig2_actual",
    "alpha",
    "split",
    "codec_id",
    "geometry_id",
    "flow_id",
    "base_batch_id",
    "y_batch_id",
    "extractor_id",
    "status",
    "exit_code",
    "reason",
    "wall_s",
    "host",
    "gpu",
    "run_dir",
)

JSON_RUN_FILES = ("config.json", "manifest.json", "artifacts.json", "walltime.txt")


class Layout:
    """Canonical output tree rooted at ``output_root``."""

    def __init__(self, output_root: Path | str = DEFAULT_OUTPUT_ROOT) -> None:
        self.root = Path(output_root)

    def diagnostics_dir(self, suite: str, run_id: str) -> Path:
        return self.root / "diagnostics" / suite / run_id

    def extractor_dir(self, name: str) -> Path:
        return self.root / "extractors" / name

    def protocol_path(self, name: str) -> Path:
        return self.root / "protocols" / f"{name}.json"

    def codec_dir(self, dataset: str, D: int, seed: int) -> Path:
        return self.root / "codecs" / dataset / f"D_{int(D)}" / f"seed_{int(seed)}"

    def geometry_dir(self, dataset: str, D: int, seed: int, geometry_id: str) -> Path:
        return (
            self.root
            / "geometry"
            / dataset
            / f"D_{int(D)}"
            / f"seed_{int(seed)}"
            / geometry_id
        )

    def flow_dir(self, dataset: str, D: int, seed: int, flow_id: str) -> Path:
        return (
            self.root
            / "flows"
            / dataset
            / f"D_{int(D)}"
            / f"seed_{int(seed)}"
            / flow_id
        )

    def sample_dir(
        self,
        dataset: str,
        D: int,
        seed: int,
        flow_id: str,
        y_batch_id: str,
        artifact_id: str,
    ) -> Path:
        return (
            self.root
            / "samples"
            / dataset
            / f"D_{int(D)}"
            / f"seed_{int(seed)}"
            / flow_id
            / y_batch_id
            / artifact_id
        )

    def y_batch_dir(
        self,
        dataset: str,
        D: int,
        seed: int,
        flow_id: str,
        y_batch_id: str,
    ) -> Path:
        """Shared inverse result reused by groups that share one flow model."""
        return (
            self.root
            / "samples"
            / dataset
            / f"D_{int(D)}"
            / f"seed_{int(seed)}"
            / flow_id
            / y_batch_id
            / "y_batch"
        )

    def evaluation_dir(self, dataset: str, D: int, seed: int, eval_id: str) -> Path:
        return (
            self.root
            / "evaluation"
            / dataset
            / f"D_{int(D)}"
            / f"seed_{int(seed)}"
            / eval_id
        )


def get_job_tag(explicit: str | None = None) -> str:
    if explicit:
        return str(explicit)
    jobname = os.environ.get("LSB_JOBNAME")
    jobid = os.environ.get("LSB_JOBID")
    if jobname and jobid:
        return f"{jobname}_{jobid}"
    return f"local_{os.getpid()}"


def _describe_file(path: Path) -> dict[str, Any]:
    """Cheap metadata inspection that does not decompress large checkpoints."""
    info: dict[str, Any] = {"size_bytes": path.stat().st_size}
    suffix = path.suffix.lower()
    if suffix == ".npy":
        try:
            array = np.load(path, mmap_mode="r", allow_pickle=False)
            info["dtype"] = str(array.dtype)
            info["shape"] = list(array.shape)
            del array
        except Exception:  # noqa: BLE001, S110 - metadata is optional
            pass
    elif suffix == ".npz":
        try:
            with np.load(path, allow_pickle=False) as archive:
                shapes = {}
                dtypes = {}
                for key in archive.files:
                    arr = archive[key]
                    shapes[key] = list(arr.shape)
                    dtypes[key] = str(arr.dtype)
                info["shape"] = shapes
                info["dtype"] = dtypes
        except Exception:  # noqa: BLE001, S110 - metadata is optional
            pass
    return info


class RunContext:
    """Context manager that produces a complete auditable run directory."""

    def __init__(
        self,
        run_dir: Path | str,
        *,
        stage: str,
        run_id: str | None = None,
        config: dict[str, Any] | None = None,
        inputs: dict[str, Any] | None = None,
        logs_root: Path | str | None = None,
        job_tag: str | None = None,
        worker: str | int | None = None,
        device: Any = None,
        force: bool = False,
        status: str = STATUS_OK,
        reason: str | None = None,
    ) -> None:
        self.run_dir = Path(run_dir)
        self.stage = stage
        self.run_id = run_id or self.run_dir.name
        self.config = dict(config or {})
        self.inputs = dict(inputs or {})
        self.logs_root = Path(logs_root) if logs_root is not None else None
        self.job_tag = get_job_tag(job_tag)
        self.worker = "" if worker is None else str(worker)
        self.device = device
        self.force = force
        self.status = status
        self.reason = reason
        self.exit_code = 0
        self.timings: dict[str, float] = {}
        self.extra: dict[str, Any] = {}
        self.outputs: list[dict[str, Any]] = []
        self.start_wall = time.time()
        self.start_utc = utc_now()
        self.wall_seconds: float | None = None
        self.config_hash = config_hash(self.config)
        self._entered = False
        self._exited = False

    # -- lifecycle ---------------------------------------------------------

    def __enter__(self) -> Self:
        if self._entered:
            return self
        self._entered = True
        if self.run_dir.exists() and not self.force:
            manifest_path = self.run_dir / "manifest.json"
            if manifest_path.is_file():
                try:
                    existing = json.loads(manifest_path.read_text(encoding="utf-8"))
                except Exception:  # noqa: BLE001
                    existing = {}
                if existing.get("status") == STATUS_OK:
                    raise FileExistsError(
                        f"run already completed: {self.run_dir} "
                        f"(use force=True to overwrite)"
                    )
        self.run_dir.mkdir(parents=True, exist_ok=True)
        config_payload = {
            "schema_version": SCHEMA_VERSION,
            "run_id": self.run_id,
            "stage": self.stage,
            "config_hash": self.config_hash,
            "config": self.config,
            "inputs": self.inputs,
            "job_tag": self.job_tag,
            "git_commit": git_commit(),
        }
        atomic_write_json(self.run_dir / "config.json", config_payload)
        self._write_artifacts()
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        if self._exited:
            return False
        self._exited = True
        if exc is not None:
            self.status = STATUS_FAILED
            self.exit_code = 1
            self.reason = (
                f"{type(exc).__name__}: {exc}" if not self.reason else self.reason
            )
        self.wall_seconds = time.time() - self.start_wall
        self._write_artifacts()
        self._write_manifest()
        self._append_job_manifest_row()
        return False

    # -- recording ---------------------------------------------------------

    def set_status(
        self,
        status: str,
        *,
        reason: str | None = None,
        exit_code: int = 0,
    ) -> None:
        self.status = status
        if reason is not None:
            self.reason = reason
        self.exit_code = int(exit_code)

    def add_timing(self, name: str, seconds: float) -> None:
        self.timings[name] = float(seconds)

    def update_manifest(self, **fields: Any) -> None:
        self.extra.update(fields)

    def add_input(
        self,
        role: str,
        *,
        run_id: str | None = None,
        path: Path | str | None = None,
        sha256: str | None = None,
        artifact_id: str | None = None,
    ) -> None:
        entry: dict[str, Any] = {"role": role}
        if run_id is not None:
            entry["run_id"] = run_id
        if path is not None:
            entry["path"] = str(path)
        if sha256 is not None:
            entry["sha256"] = sha256
        elif path is not None and Path(path).is_file():
            entry["sha256"] = sha256_file(path)
        if artifact_id is not None:
            entry["artifact_id"] = artifact_id
        self.inputs[role] = entry

    def record(
        self,
        role: str,
        path: Path | str,
        *,
        artifact_id: str | None = None,
        relative_path: str | None = None,
    ) -> dict[str, Any]:
        file_path = Path(path)
        if not file_path.is_file():
            raise FileNotFoundError(f"cannot record missing artifact: {file_path}")
        try:
            rel = str(file_path.resolve().relative_to(self.run_dir.resolve()))
        except ValueError:
            rel = relative_path or str(file_path)
        entry: dict[str, Any] = {
            "artifact_id": artifact_id or role,
            "role": role,
            "relative_path": rel,
            "sha256": sha256_file(file_path),
            **_describe_file(file_path),
        }
        self.outputs = [
            existing
            for existing in self.outputs
            if not (
                existing.get("role") == entry["role"]
                and existing.get("relative_path") == entry["relative_path"]
            )
        ]
        self.outputs.append(entry)
        self._write_artifacts()
        return entry

    def write_json_artifact(self, role: str, filename: str, data: Any) -> Path:
        path = self.run_dir / filename
        atomic_write_json(path, data)
        self.record(role, path)
        return path

    def write_text_artifact(self, role: str, filename: str, text: str) -> Path:
        path = self.run_dir / filename
        atomic_write_text(path, text)
        self.record(role, path)
        return path

    # -- serialization -----------------------------------------------------

    def _write_artifacts(self) -> None:
        payload = {
            "schema_version": SCHEMA_VERSION,
            "run_id": self.run_id,
            "stage": self.stage,
            "inputs": self.inputs,
            "outputs": self.outputs,
        }
        atomic_write_json(self.run_dir / "artifacts.json", payload)

    def _manifest_payload(self) -> dict[str, Any]:
        env = environment_info()
        if self.device is not None:
            try:
                env["device"] = device_label(self.device)
            except Exception:  # noqa: BLE001
                env["device"] = str(self.device)
        payload: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "run_id": self.run_id,
            "stage": self.stage,
            "status": self.status,
            "reason": self.reason or "",
            "exit_code": int(self.exit_code),
            "config_hash": self.config_hash,
            "git_commit": git_commit(),
            "job_tag": self.job_tag,
            "worker": self.worker,
            "start_time": self.start_utc,
            "end_time": utc_now(),
            "wall_seconds": self.wall_seconds,
            "timings": dict(self.timings),
            "host": host_name(),
            "gpu": env.get("gpu", "none"),
            "device": env.get("device", ""),
            "cuda_visible_devices": env.get("cuda_visible_devices", ""),
            "run_dir": str(self.run_dir),
            "artifacts": [
                {
                    "role": item["role"],
                    "artifact_id": item["artifact_id"],
                    "relative_path": item["relative_path"],
                    "sha256": item["sha256"],
                }
                for item in self.outputs
            ],
        }
        payload.update(self.extra)
        return payload

    def _write_manifest(self) -> None:
        manifest = self._manifest_payload()
        atomic_write_json(self.run_dir / "manifest.json", manifest)
        write_key_values(
            self.run_dir / "walltime.txt",
            {
                "run_id": self.run_id,
                "stage": self.stage,
                "status": self.status,
                "exit_code": self.exit_code,
                "reason": manifest.get("reason", ""),
                "wall_seconds": (
                    "" if self.wall_seconds is None else f"{self.wall_seconds:.6f}"
                ),
                "host": manifest.get("host", ""),
                "gpu": manifest.get("gpu", ""),
                "job_tag": self.job_tag,
            },
        )

    def _manifest_row(self) -> dict[str, Any]:
        manifest = self._manifest_payload()
        return {
            "job_tag": self.job_tag,
            "worker": self.worker,
            "run_id": self.run_id,
            "stage": self.stage,
            "dataset": manifest.get("dataset", ""),
            "D": manifest.get("D", ""),
            "seed": manifest.get("seed", ""),
            "group": manifest.get("group", ""),
            "inflation": manifest.get("inflation", ""),
            "match_mode": manifest.get("match_mode", ""),
            "sig2_ref": manifest.get("sig2_ref", ""),
            "sig2_actual": manifest.get("sig2_actual", ""),
            "alpha": manifest.get("alpha", ""),
            "split": manifest.get("split", ""),
            "codec_id": manifest.get("codec_id", ""),
            "geometry_id": manifest.get("geometry_id", ""),
            "flow_id": manifest.get("flow_id", ""),
            "base_batch_id": manifest.get("base_batch_id", ""),
            "y_batch_id": manifest.get("y_batch_id", ""),
            "extractor_id": manifest.get("extractor_id", ""),
            "status": self.status,
            "exit_code": self.exit_code,
            "reason": self.reason or "",
            "wall_s": ("" if self.wall_seconds is None else f"{self.wall_seconds:.6f}"),
            "host": manifest.get("host", ""),
            "gpu": manifest.get("gpu", ""),
            "run_dir": str(self.run_dir),
        }

    def _append_job_manifest_row(self) -> None:
        if self.logs_root is None:
            return
        append_manifest_row(self.logs_root, self.job_tag, self._manifest_row())


def append_manifest_row(
    logs_root: Path | str, job_tag: str, row: dict[str, Any]
) -> Path:
    job_dir = Path(logs_root) / job_tag
    job_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = job_dir / "manifest.tsv"
    lock_path = job_dir / ".manifest.lock"
    normalized = {column: row.get(column, "") for column in MANIFEST_COLUMNS}
    with lock_path.open("a+", encoding="utf-8") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        try:
            needs_header = (
                not manifest_path.is_file() or manifest_path.stat().st_size == 0
            )
            with manifest_path.open("a", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(
                    handle,
                    fieldnames=list(MANIFEST_COLUMNS),
                    delimiter="\t",
                    lineterminator="\n",
                )
                if needs_header:
                    writer.writeheader()
                writer.writerow(normalized)
                handle.flush()
                os.fsync(handle.fileno())
        finally:
            fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
    return manifest_path


def read_manifest_tsv(path: Path | str) -> list[dict[str, str]]:
    file_path = Path(path)
    if not file_path.is_file():
        return []
    with file_path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def load_manifest(run_dir: Path | str) -> dict[str, Any]:
    path = Path(run_dir) / "manifest.json"
    if not path.is_file():
        raise FileNotFoundError(f"missing manifest.json in {run_dir}")
    return json.loads(path.read_text(encoding="utf-8"))


def load_artifacts(run_dir: Path | str) -> dict[str, Any]:
    path = Path(run_dir) / "artifacts.json"
    if not path.is_file():
        raise FileNotFoundError(f"missing artifacts.json in {run_dir}")
    return json.loads(path.read_text(encoding="utf-8"))


def artifact_path(run_dir: Path | str, artifact: dict[str, Any]) -> Path:
    rel = Path(artifact["relative_path"])
    return rel if rel.is_absolute() else Path(run_dir) / rel


def verify_run(run_dir: Path | str) -> dict[str, Any]:
    """Check a run directory for missing/corrupt files and hash mismatches."""
    directory = Path(run_dir)
    problems: list[dict[str, Any]] = []
    status = None
    if not directory.is_dir():
        return {
            "run_dir": str(directory),
            "status": None,
            "ok": False,
            "problems": [{"kind": "missing_run_dir", "path": str(directory)}],
        }
    for name in JSON_RUN_FILES:
        path = directory / name
        if not path.is_file() or path.stat().st_size == 0:
            problems.append({"kind": "missing_file", "file": name})
    for name in ("config.json", "manifest.json", "artifacts.json"):
        path = directory / name
        if path.is_file():
            try:
                json.loads(path.read_text(encoding="utf-8"))
            except Exception as exc:  # noqa: BLE001
                problems.append(
                    {"kind": "corrupt_json", "file": name, "error": str(exc)}
                )
    manifest_path = directory / "manifest.json"
    if manifest_path.is_file():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            status = manifest.get("status")
        except Exception:  # noqa: BLE001 - already reported above
            manifest = {}
    else:
        manifest = {}
    artifacts = []
    artifacts_path = directory / "artifacts.json"
    if artifacts_path.is_file():
        try:
            artifacts = json.loads(artifacts_path.read_text(encoding="utf-8")).get(
                "outputs", []
            )
        except Exception:  # noqa: BLE001 - already reported above
            artifacts = []
    for item in artifacts:
        rel = item.get("relative_path")
        if not rel:
            problems.append({"kind": "artifact_missing_path", "artifact": item})
            continue
        path = Path(rel)
        if not path.is_absolute():
            path = directory / path
        if not path.is_file():
            problems.append(
                {
                    "kind": "missing_artifact",
                    "artifact_id": item.get("artifact_id", item.get("role")),
                    "path": str(path),
                }
            )
            continue
        expected = item.get("sha256")
        if expected:
            actual = sha256_file(path)
            if actual != expected:
                problems.append(
                    {
                        "kind": "sha256_mismatch",
                        "artifact_id": item.get("artifact_id", item.get("role")),
                        "path": str(path),
                        "expected": expected,
                        "actual": actual,
                    }
                )
    return {
        "run_dir": str(directory),
        "run_id": manifest.get("run_id", directory.name),
        "status": status,
        "ok": not problems,
        "problems": problems,
    }


def find_run_dirs(output_root: Path | str) -> list[Path]:
    root = Path(output_root)
    if not root.is_dir():
        return []
    return sorted({path.parent for path in root.rglob("manifest.json")})


def list_runs(output_root: Path | str) -> list[dict[str, Any]]:
    runs: list[dict[str, Any]] = []
    for run_dir in find_run_dirs(output_root):
        try:
            manifest = load_manifest(run_dir)
        except Exception as exc:  # noqa: BLE001
            manifest = {
                "run_dir": str(run_dir),
                "status": "corrupt",
                "reason": str(exc),
            }
        manifest = dict(manifest)
        manifest["run_dir"] = str(run_dir)
        runs.append(manifest)
    return runs


def rows_to_csv(
    path: Path | str, rows: Iterable[dict[str, Any]], columns: list[str] | None = None
) -> Path:
    row_list = list(rows)
    if columns is None:
        columns = []
        for row in row_list:
            for key in row:
                if key not in columns:
                    columns.append(key)
    lines = [",".join(columns)]
    for row in row_list:
        values = []
        for column in columns:
            value = row.get(column, "")
            text = "" if value is None else str(value)
            if any(ch in text for ch in ',"\n'):
                text = '"' + text.replace('"', '""') + '"'
            values.append(text)
        lines.append(",".join(values))
    return atomic_write_text(path, "\n".join(lines) + "\n")

"""Shared helpers for the image-generation experiment package."""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import platform
import random
import socket
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Self

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------------------
# JSON / hashing / atomic file IO
# ---------------------------------------------------------------------------


def _json_default(obj: Any) -> Any:
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    if hasattr(obj, "item") and not isinstance(obj, (str, bytes)):
        try:
            return obj.item()
        except Exception:  # noqa: BLE001, S110 - fall back to repr below
            pass
    if isinstance(obj, (set, frozenset)):
        return sorted(obj)
    if hasattr(obj, "name") and type(obj).__module__ == "torch":
        return str(obj)
    return repr(obj)


def canonical_json(data: Any) -> str:
    """Stable JSON encoding used for config hashes."""
    return json.dumps(
        data,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        default=_json_default,
    )


def pretty_json(data: Any) -> str:
    return json.dumps(data, indent=2, ensure_ascii=False, default=_json_default) + "\n"


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path | str, chunk_size: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def config_hash(config: Any, length: int = 16) -> str:
    return sha256_bytes(canonical_json(config).encode("utf-8"))[:length]


def atomic_write_bytes(path: Path | str, data: bytes) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{target.name}.", suffix=".tmp", dir=str(target.parent)
    )
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, target)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except FileNotFoundError:
            pass
        raise
    return target


def atomic_write_text(path: Path | str, text: str) -> Path:
    return atomic_write_bytes(path, text.encode("utf-8"))


def atomic_write_json(path: Path | str, data: Any, indent: int = 2) -> Path:
    text = (
        json.dumps(data, indent=indent, ensure_ascii=False, default=_json_default)
        + "\n"
    )
    return atomic_write_text(path, text)


def _atomic_numpy_path(path: Path | str) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    return target


def atomic_save_npy(path: Path | str, array: np.ndarray) -> Path:
    target = _atomic_numpy_path(path)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{target.name}.", suffix=".npy", dir=str(target.parent)
    )
    os.close(fd)
    try:
        with Path(tmp_name).open("wb") as handle:
            np.save(handle, array, allow_pickle=False)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, target)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except FileNotFoundError:
            pass
        raise
    return target


def atomic_save_npz(path: Path | str, **arrays: np.ndarray) -> Path:
    target = _atomic_numpy_path(path)
    # np.savez_compressed appends .npz when the suffix is missing, so write to a
    # temporary name that already ends in .npz and then replace atomically.
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{target.stem}.", suffix=".npz", dir=str(target.parent)
    )
    os.close(fd)
    try:
        with Path(tmp_name).open("wb") as handle:
            np.savez_compressed(handle, **arrays)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, target)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except FileNotFoundError:
            pass
        raise
    return target


def read_key_values(path: Path | str) -> dict[str, str]:
    values: dict[str, str] = {}
    file_path = Path(path)
    if not file_path.is_file():
        return values
    for line in file_path.read_text(encoding="utf-8").splitlines():
        key, sep, value = line.partition("=")
        if sep:
            values[key.strip()] = value.strip()
    return values


def write_key_values(path: Path | str, values: dict[str, Any]) -> Path:
    lines = [f"{key}={values[key]}" for key in values]
    return atomic_write_text(path, "\n".join(lines) + "\n")


# ---------------------------------------------------------------------------
# Time / environment / reproducibility
# ---------------------------------------------------------------------------


def utc_now() -> str:
    return dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def host_name() -> str:
    return socket.gethostname()


def gpu_name() -> str:
    try:
        import torch

        if torch.cuda.is_available():
            return torch.cuda.get_device_name(0)
    except Exception:  # noqa: BLE001, S110 - environment reporting must not fail runs
        pass
    return "none"


def environment_info() -> dict[str, str]:
    return {
        "host": host_name(),
        "platform": platform.platform(),
        "gpu": gpu_name(),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
    }


def git_commit(repo_root: Path | str = REPO_ROOT) -> str:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(repo_root),
            check=True,
            capture_output=True,
            text=True,
        )
        return result.stdout.strip()
    except Exception:  # noqa: BLE001 - metadata is best-effort
        return "unknown"


def resolve_device(device: str | None = "auto"):
    import torch

    if device is None or device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    resolved = torch.device(device)
    if resolved.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but torch.cuda.is_available() is False")
    return resolved


def device_label(device: Any) -> str:
    import torch

    resolved = torch.device(device)
    if resolved.type == "cuda":
        index = 0 if resolved.index is None else resolved.index
        return f"cuda:{index}:{torch.cuda.get_device_name(index)}"
    return str(resolved)


def set_seed(seed: int | None) -> None:
    if seed is None:
        return
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed % (2**32))
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except Exception:  # noqa: BLE001, S110 - torch is optional for pure numpy tools
        pass


class Timer:
    """Simple wall-clock timer usable as a context manager."""

    def __init__(self) -> None:
        self.start: float | None = None
        self.end: float | None = None
        self.seconds: float | None = None

    def __enter__(self) -> Self:
        self.start = time.perf_counter()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.end = time.perf_counter()
        self.seconds = self.end - (self.start or self.end)

    def stop(self) -> float:
        if self.start is None:
            raise RuntimeError("Timer was not started")
        self.end = time.perf_counter()
        self.seconds = self.end - self.start
        return self.seconds


# ---------------------------------------------------------------------------
# Numerical validation helpers
# ---------------------------------------------------------------------------


def assert_finite(value: Any, name: str = "value") -> None:
    """Raise ValueError if a tensor/array contains NaN or Inf."""
    try:
        import torch

        if isinstance(value, torch.Tensor):
            finite = bool(torch.isfinite(value).all().item())
            if not finite:
                raise ValueError(f"{name} contains non-finite values")
            return
    except ImportError:  # pragma: no cover - torch is installed in this project
        pass
    array = np.asarray(value)
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} contains non-finite values")


def is_finite(value: Any) -> bool:
    try:
        assert_finite(value)
    except ValueError:
        return False
    return True


def format_problems(problems: list[dict[str, Any]]) -> str:
    rendered = []
    for problem in problems:
        kind = problem.get("kind", "problem")
        detail = (
            problem.get("path")
            or problem.get("file")
            or problem.get("artifact_id")
            or ""
        )
        rendered.append(f"{kind}:{detail}" if detail else str(kind))
    return "; ".join(rendered) if rendered else "unknown"


def is_completed_run(
    run_dir: Path | str, *, allowed_statuses: tuple[str, ...] = ("ok",)
) -> bool:
    manifest_path = Path(run_dir) / "manifest.json"
    if not manifest_path.is_file():
        return False
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001 - corrupt manifest is not a completed run
        return False
    if not isinstance(manifest, dict):
        return False
    return manifest.get("status") in allowed_statuses


def positive_int(
    value: Any,
    name: str,
    *,
    allow_zero: bool = False,
    error_cls: type[Exception] = ValueError,
    require_int_type: bool = False,
) -> int:
    if require_int_type:
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
            raise TypeError(f"{name} must be an integer, got {value!r}")
        number = int(value)
        if number < 0 or (number == 0 and not allow_zero):
            qualifier = "non-negative" if allow_zero else "positive"
            raise error_cls(f"{name} must be {qualifier}, got {value!r}")
        return number
    if isinstance(value, bool) or int(value) < (0 if allow_zero else 1):
        if allow_zero:
            raise error_cls(f"{name} must be non-negative, got {value!r}")
        raise error_cls(f"{name} must be a positive integer, got {value!r}")
    return int(value)


SEED_MODULUS = 2**32


def seed_value(seed: int, offset: int = 0) -> int:
    return (int(seed) + int(offset)) % SEED_MODULUS


def json_safe(value: Any, *, non_finite_none: bool = False) -> Any:
    if isinstance(value, dict):
        return {
            str(key): json_safe(item, non_finite_none=non_finite_none)
            for key, item in value.items()
        }
    if isinstance(value, (list, tuple, set)):
        return [json_safe(item, non_finite_none=non_finite_none) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        number = float(value)
        return number if (not non_finite_none or np.isfinite(number)) else None
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, float):
        return value if (not non_finite_none or np.isfinite(value)) else None
    return value


def format_float(value: float) -> str:
    """Compact, filesystem-safe token for a float (e.g. 1e-4 -> 1e-04)."""
    if value == 0:
        return "0"
    text = f"{float(value):.6g}"
    return text.replace("+", "")


def sanitize_token(text: str) -> str:
    allowed = set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._-")
    cleaned = "".join(ch if ch in allowed else "_" for ch in str(text))
    return cleaned or "na"

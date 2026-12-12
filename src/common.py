"""Shared utilities: config loading, paths, seeding, logging, JSON/JSONL, metrics."""
from __future__ import annotations

import json
import logging
import os
import platform
import random
import sys
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]

_LOGGERS: dict[str, logging.Logger] = {}


# --------------------------------------------------------------------------- paths
def resolve_path(path_like: str | os.PathLike[str]) -> Path:
    """Resolve a config path against the repository root."""
    p = Path(path_like)
    return p if p.is_absolute() else (REPO_ROOT / p)


def ensure_dir(path_like: str | os.PathLike[str]) -> Path:
    p = resolve_path(path_like)
    p.mkdir(parents=True, exist_ok=True)
    return p


def load_config(path: str | os.PathLike[str]) -> dict:
    import yaml

    cfg_path = resolve_path(path)
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if not isinstance(cfg, dict):
        raise ValueError(f"config {cfg_path} did not parse to a mapping")
    cfg["_config_path"] = str(cfg_path)
    return cfg


def get_cfg(cfg: dict, dotted: str, default: Any = None) -> Any:
    node: Any = cfg
    for part in dotted.split("."):
        if not isinstance(node, dict) or part not in node:
            return default
        node = node[part]
    return node


def cfg_lineages(cfg: dict, only: Iterable[str] | None = None) -> dict[str, list[str]]:
    """Return {lineage: [conditions]} requested by ``run.lineages`` (optionally filtered)."""
    run = cfg.get("run", {}).get("lineages") or {}
    out: dict[str, list[str]] = {}
    for name, conds in run.items():
        if name not in cfg.get("lineages", {}):
            raise KeyError(f"run.lineages references unknown lineage {name!r}")
        if only is not None and name not in set(only):
            continue
        out[name] = [str(c) for c in conds]
    return out


def path_setup(cfg: dict) -> dict[str, Path]:
    paths = {
        "data": resolve_path(cfg["paths"]["data"]),
        "results": resolve_path(cfg["paths"]["results"]),
        "checkpoints": resolve_path(cfg["paths"]["checkpoints"]),
        "states": resolve_path(cfg["paths"]["states"]),
        "keys": resolve_path(cfg["paths"]["keys"]),
        "injection": resolve_path(cfg["paths"]["injection"]),
        "judge": resolve_path(cfg["paths"]["judge"]),
        "figures": resolve_path(cfg["paths"]["figures"]),
        "metrics": resolve_path(cfg["paths"]["metrics"]),
    }
    for key in ("results", "checkpoints", "states", "keys", "injection", "judge", "figures"):
        paths[key].mkdir(parents=True, exist_ok=True)
    return paths


def data_dir(cfg: dict) -> Path:
    return resolve_path(cfg["paths"]["data"])


def checkpoint_dir(cfg: dict, lineage: str, condition: str) -> Path:
    p = resolve_path(cfg["paths"]["checkpoints"]) / lineage / condition_key(condition)
    p.mkdir(parents=True, exist_ok=True)
    return p


def state_dir(cfg: dict, lineage: str, condition: str) -> Path:
    p = resolve_path(cfg["paths"]["states"]) / lineage / condition_key(condition)
    p.mkdir(parents=True, exist_ok=True)
    return p


def key_dir(cfg: dict, lineage: str, condition: str) -> Path:
    p = resolve_path(cfg["paths"]["keys"]) / lineage / condition_key(condition)
    p.mkdir(parents=True, exist_ok=True)
    return p


def injection_dir(cfg: dict, lineage: str, condition: str) -> Path:
    p = resolve_path(cfg["paths"]["injection"]) / lineage / condition_key(condition)
    p.mkdir(parents=True, exist_ok=True)
    return p


def figures_dir(cfg: dict) -> Path:
    p = resolve_path(cfg["paths"]["figures"])
    p.mkdir(parents=True, exist_ok=True)
    return p


# --------------------------------------------------------------------------- naming
def condition_key(condition: str) -> str:
    """Map a short condition id (``A``) to the metrics/artefact key (``condition_A``)."""
    c = str(condition)
    return c if c.startswith("condition") else f"condition_{c}"


def condition_letter(condition: str) -> str:
    c = str(condition)
    return c.split("_")[-1] if c.startswith("condition") else c


def generations(cfg: dict) -> list[str]:
    n = int(get_cfg(cfg, "rsi.n_generations", 3))
    return [f"M{i}" for i in range(n + 1)]


# --------------------------------------------------------------------------- seeding
def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.use_deterministic_algorithms(True, warn_only=True)
    except Exception:  # pragma: no cover - torch always present in this project
        pass


def set_threads(n: int | None) -> None:
    if n is None:
        return
    try:
        import torch

        torch.set_num_threads(max(1, int(n)))
    except Exception:  # pragma: no cover
        pass


# --------------------------------------------------------------------------- logging
def get_logger(name: str = "optokey") -> logging.Logger:
    if name in _LOGGERS:
        return _LOGGERS[name]
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(logging.Formatter("%(asctime)s | %(levelname)-7s | %(name)s | %(message)s", "%H:%M:%S"))
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        logger.propagate = False
    _LOGGERS[name] = logger
    return logger


# --------------------------------------------------------------------------- json / jsonl
def jsonable(obj: Any) -> Any:
    """Recursively convert numpy / torch / Path values into JSON-safe Python objects."""
    if obj is None or isinstance(obj, (str, bool, int)):
        return obj
    if isinstance(obj, float):
        return None if (obj != obj or obj in (float("inf"), float("-inf"))) else obj
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, np.generic):
        return jsonable(obj.item())
    if isinstance(obj, np.ndarray):
        return [jsonable(v) for v in obj.tolist()]
    if isinstance(obj, dict):
        return {str(k): jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [jsonable(v) for v in obj]
    try:
        import torch

        if isinstance(obj, torch.Tensor):
            return jsonable(obj.detach().cpu().numpy())
    except Exception:  # pragma: no cover
        pass
    return obj


def read_json(path: str | os.PathLike[str]) -> Any:
    with open(resolve_path(path), "r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path: str | os.PathLike[str], obj: Any) -> Path:
    p = resolve_path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(jsonable(obj), f, indent=2, ensure_ascii=False)
    os.replace(tmp, p)
    return p


def read_jsonl(path: str | os.PathLike[str]) -> list[dict]:
    p = resolve_path(path)
    records: list[dict] = []
    with open(p, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def write_jsonl(path: str | os.PathLike[str], records: Iterable[dict]) -> Path:
    p = resolve_path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(jsonable(rec), ensure_ascii=False) + "\n")
    os.replace(tmp, p)
    return p


# --------------------------------------------------------------------------- metrics
def deep_merge(base: dict, update: dict) -> dict:
    """Recursively merge ``update`` into ``base`` (update wins on scalars)."""
    out = dict(base)
    for key, value in update.items():
        if key in out and isinstance(out[key], dict) and isinstance(value, dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def load_metrics(path: str | os.PathLike[str]) -> dict:
    p = resolve_path(path)
    if not p.exists():
        return {}
    try:
        data = read_json(p)
        return data if isinstance(data, dict) else {}
    except json.JSONDecodeError:
        return {}


def _acquire_file_lock(lock_path: Path, timeout: float = 120.0, stale: float = 600.0) -> None:
    """Best-effort cross-process lock (O_EXCL create) for read-modify-write cycles."""
    t0 = time.time()
    while True:
        try:
            fd = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fd, str(os.getpid()).encode())
            os.close(fd)
            return
        except FileExistsError:
            try:
                if time.time() - lock_path.stat().st_mtime > stale:  # abandoned lock
                    os.unlink(lock_path)
                    continue
            except FileNotFoundError:
                continue
            if time.time() - t0 > timeout:
                raise TimeoutError(f"timed out waiting for metrics lock {lock_path}")
            time.sleep(0.05)


def _release_file_lock(lock_path: Path) -> None:
    try:
        os.unlink(lock_path)
    except FileNotFoundError:
        pass


def merge_metrics(path: str | os.PathLike[str], update: dict) -> dict:
    """Deep-merge ``update`` into the metrics JSON atomically under a file lock."""
    p = resolve_path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    lock = p.with_suffix(p.suffix + ".lock")
    _acquire_file_lock(lock)
    try:
        merged = deep_merge(load_metrics(p), jsonable(update))
        write_json(p, merged)
    finally:
        _release_file_lock(lock)
    return merged


# --------------------------------------------------------------------------- misc
def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def run_meta(cfg: dict) -> dict:
    try:
        import torch

        torch_version = torch.__version__
    except Exception:  # pragma: no cover
        torch_version = None
    return {
        "config_path": cfg.get("_config_path"),
        "python": sys.version.split()[0],
        "torch": torch_version,
        "platform": platform.platform(),
        "seed": cfg.get("seed"),
        "created_utc": utc_now(),
    }


class Timer:
    """Tiny context manager: ``with Timer() as t: ...; t.seconds``."""

    def __init__(self) -> None:
        self.seconds = 0.0
        self._t0 = 0.0

    def __enter__(self) -> "Timer":
        self._t0 = time.perf_counter()
        return self

    def __exit__(self, *exc: object) -> bool:
        self.seconds = time.perf_counter() - self._t0
        return False


@contextmanager
def log_stage(logger: logging.Logger, name: str):
    logger.info("=== %s: start ===", name)
    t = Timer()
    with t:
        yield t
    logger.info("=== %s: done in %.1fs ===", name, t.seconds)

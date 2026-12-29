"""Container-aware CPU runtime helpers for Cloudera CML execution."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

_DEFAULT_CGROUP_V2_CPU_MAX = Path("/sys/fs/cgroup/cpu.max")
_DEFAULT_CGROUP_V1_DIR = Path("/sys/fs/cgroup/cpu")


def _host_logical_cpus() -> int:
    if hasattr(os, "sched_getaffinity"):
        try:
            count = len(os.sched_getaffinity(0))
            if count > 0:
                return count
        except OSError:
            pass
    return os.cpu_count() or 1


def _read_cgroup_v2_cpus(cpu_max_path: Path) -> int | None:
    try:
        tokens = cpu_max_path.read_text(encoding="utf-8").strip().split()
    except OSError:
        return None
    if len(tokens) < 2 or tokens[0] == "max":
        return None
    try:
        quota = float(tokens[0])
        period = float(tokens[1])
    except ValueError:
        return None
    if quota <= 0 or period <= 0:
        return None
    return max(1, int(quota // period))


def _read_cgroup_v1_cpus(cgroup_dir: Path) -> int | None:
    try:
        quota = float((cgroup_dir / "cpu.cfs_quota_us").read_text(encoding="utf-8").strip())
        period = float((cgroup_dir / "cpu.cfs_period_us").read_text(encoding="utf-8").strip())
    except (OSError, ValueError):
        return None
    if quota <= 0 or period <= 0:
        return None
    return max(1, int(quota // period))


def detect_container_cpus(
    *,
    env: Mapping[str, str] | None = None,
    cgroup_v2_cpu_max: Path = _DEFAULT_CGROUP_V2_CPU_MAX,
    cgroup_v1_dir: Path = _DEFAULT_CGROUP_V1_DIR,
) -> int:
    """Detect effective CPU quota for CML/Kubernetes pods before falling back to host cores."""
    is_default_system = (
        env is None
        and cgroup_v2_cpu_max == _DEFAULT_CGROUP_V2_CPU_MAX
        and cgroup_v1_dir == _DEFAULT_CGROUP_V1_DIR
    )
    environ = os.environ if env is None else env
    host_cpus = _host_logical_cpus()

    detected: int | None = None
    raw_cdsw = environ.get("CDSW_CPU_CORES")
    if raw_cdsw is not None and raw_cdsw.strip():
        try:
            parsed = float(raw_cdsw.strip())
            if parsed > 0:
                detected = max(1, int(parsed))
        except ValueError:
            detected = None

    if detected is None:
        detected = _read_cgroup_v2_cpus(cgroup_v2_cpu_max)
    if detected is None:
        detected = _read_cgroup_v1_cpus(cgroup_v1_dir)
    if detected is None:
        return host_cpus
    return min(detected, host_cpus) if is_default_system else detected


def configure_cpu_threads(n_jobs: int | None = None, *, configure_torch: bool = True) -> int:
    """Pin BLAS/OpenMP (and optionally PyTorch intra-op) threads to container vCPU quota.

    Passing ``n_jobs=None`` or ``n_jobs <= 0`` (including ``-1``) intentionally resolves
    to the detected container quota to avoid host-core oversubscription in Kubernetes/CML.
    """
    threads = detect_container_cpus() if n_jobs is None or n_jobs <= 0 else max(1, int(n_jobs))
    val = str(threads)
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[var] = val
    if configure_torch:
        import torch

        torch.set_num_threads(threads)
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            pass
    return threads


def resolve_kv_cache_mode(
    kv_cache: bool | str,
    *,
    n_train_rows: int,
    n_oot_rows: int,
    score_chunk_size: int | None,
    will_save_model: bool,
) -> bool | str:
    """Resolve ``kv_cache`` mode for CPU efficiency and memory safety."""
    if isinstance(kv_cache, bool):
        return "kv" if kv_cache else False
    if not isinstance(kv_cache, str):
        raise ValueError(f"Invalid kv_cache value: {kv_cache!r}")

    mode = kv_cache.strip().lower()
    if mode in ("none", "false"):
        return False
    if mode in ("kv", "true"):
        return "kv"
    if mode == "repr":
        return "repr"
    if mode == "auto":
        chunked = bool(score_chunk_size and score_chunk_size > 0 and n_oot_rows > score_chunk_size)
        if will_save_model or chunked:
            return "kv" if n_train_rows <= 10_000 else "repr"
        return False
    raise ValueError(f"Invalid kv_cache value: {kv_cache!r}. Expected 'auto', 'kv', 'repr', 'none', or bool.")


def stratified_subsample(
    df: pd.DataFrame,
    target_col: str,
    max_rows: int | None,
    seed: int = 42,
) -> pd.DataFrame:
    """Cap training context rows using stratified sampling when possible."""
    if max_rows is None or max_rows <= 0 or len(df) <= max_rows:
        return df.reset_index(drop=True)
    try:
        sampled, _ = train_test_split(
            df,
            train_size=max_rows,
            stratify=df[target_col],
            random_state=seed,
        )
    except ValueError:
        sampled = df.sample(n=max_rows, random_state=seed)
    return sampled.reset_index(drop=True)


def predict_proba_chunked(
    clf: Any,
    X: pd.DataFrame,
    chunk_size: int | None = None,
) -> np.ndarray:
    """Run ``predict_proba`` in row chunks to bound CPU peak memory."""
    if chunk_size is None or chunk_size <= 0 or len(X) <= chunk_size:
        return np.asarray(clf.predict_proba(X)[:, 1], dtype=float)
    chunks = [
        np.asarray(clf.predict_proba(X.iloc[start : start + chunk_size])[:, 1], dtype=float)
        for start in range(0, len(X), chunk_size)
    ]
    return np.concatenate(chunks, axis=0)

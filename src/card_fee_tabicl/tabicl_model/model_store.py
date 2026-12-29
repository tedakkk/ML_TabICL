"""Local TabICLv2 checkpoint discovery and split-part reassembly (stdlib only)."""

from __future__ import annotations

import hashlib
import os
import tempfile
from pathlib import Path
from typing import Sequence

TABICL_V2_CHECKPOINT = "tabicl-classifier-v2-20260212.ckpt"
TABICL_V2_CHECKPOINT_SHA256 = "bdc7dbd5e4ff21f8f0456fcf90c6b7cdf72dbea960f2d05b19bec19f9b3d4ed0"
TABICL_V2_CHECKPOINT_SIZE = 110_368_038

_STREAM_CHUNK_BYTES = 4 * 1024 * 1024


def _file_has_valid_size(path: Path, expected_size: int | None) -> bool:
    if not path.is_file():
        return False
    size = path.stat().st_size
    return size == expected_size if expected_size is not None else size > 0


def _default_search_dirs() -> list[Path]:
    candidates = [
        Path.cwd() / "models",
        Path(__file__).resolve().parents[3] / "models",
    ]
    seen: set[Path] = set()
    unique: list[Path] = []
    for directory in candidates:
        key = directory.resolve(strict=False)
        if key not in seen:
            seen.add(key)
            unique.append(directory)
    return unique


def _open_temp_target(directory: Path, checkpoint_name: str) -> tuple[Path, object]:
    tmp = tempfile.NamedTemporaryFile(
        dir=directory,
        prefix=f".{checkpoint_name}.",
        suffix=".tmp",
        delete=False,
    )
    return Path(tmp.name), tmp


def resolve_tabicl_model_path(
    model_path: Path | str | None = None,
    *,
    checkpoint_name: str = TABICL_V2_CHECKPOINT,
    search_dirs: Sequence[Path] | None = None,
    expected_sha256: str | None = None,
    expected_size: int | None = None,
    cache_dir: Path | None = None,
) -> Path | None:
    """Resolve explicit, env, local, or split-part TabICLv2 checkpoint path."""
    if model_path is not None and str(model_path).strip():
        return Path(model_path)

    env_val = os.environ.get("TABICL_MODEL_PATH", "").strip()
    if env_val:
        return Path(env_val)

    if checkpoint_name == TABICL_V2_CHECKPOINT:
        if expected_sha256 is None:
            expected_sha256 = TABICL_V2_CHECKPOINT_SHA256
        if expected_size is None:
            expected_size = TABICL_V2_CHECKPOINT_SIZE

    dirs = [Path(d) for d in search_dirs] if search_dirs is not None else _default_search_dirs()

    # Pass 1: existing reassembled checkpoint.
    for directory in dirs:
        target = directory / checkpoint_name
        if _file_has_valid_size(target, expected_size):
            return target

    # Pass 2: split chunks (<50 MiB each so GitHub source ZIP carries weights without LFS).
    for directory in dirs:
        if not directory.is_dir():
            continue
        parts = sorted(
            p for p in directory.glob(f"{checkpoint_name}.part*")
            if p.is_file() and not p.name.endswith(".tmp")
        )
        if not parts:
            continue

        dest_dir = directory
        try:
            tmp_path, tmp_handle = _open_temp_target(dest_dir, checkpoint_name)
        except OSError:
            fallback_dir = (
                Path(cache_dir)
                if cache_dir is not None
                else Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "ml_tabicl" / "models"
            )
            cached = fallback_dir / checkpoint_name
            if _file_has_valid_size(cached, expected_size):
                return cached
            fallback_dir.mkdir(parents=True, exist_ok=True)
            dest_dir = fallback_dir
            tmp_path, tmp_handle = _open_temp_target(dest_dir, checkpoint_name)

        digest = hashlib.sha256()
        total_bytes = 0
        try:
            with tmp_handle as fout:
                for part in parts:
                    with part.open("rb") as fin:
                        while True:
                            chunk = fin.read(_STREAM_CHUNK_BYTES)
                            if not chunk:
                                break
                            fout.write(chunk)
                            digest.update(chunk)
                            total_bytes += len(chunk)

            if expected_size is not None and total_bytes != expected_size:
                raise ValueError(
                    f"Reassembled checkpoint '{checkpoint_name}' size mismatch: "
                    f"expected {expected_size} bytes, got {total_bytes} bytes."
                )
            actual_sha256 = digest.hexdigest()
            if expected_sha256 is not None and actual_sha256 != expected_sha256:
                raise ValueError(
                    f"Reassembled checkpoint '{checkpoint_name}' SHA-256 mismatch: "
                    f"expected {expected_sha256}, got {actual_sha256}."
                )

            final_path = dest_dir / checkpoint_name
            os.replace(tmp_path, final_path)
            return final_path
        except Exception:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass
            raise

    return None

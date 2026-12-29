"""Pure LightGBM subpackage (zero torch/tabicl imports; lazy so runner avoids eager libomp load)."""

from __future__ import annotations

import importlib
from typing import Any

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "fit_predict_lgbm": (".runner", "fit_predict_lgbm"),
    "fit_predict_lgbm_tuned": (".runner", "fit_predict_lgbm_tuned"),
    "run_lgbm_worker": (".runner", "run_lgbm_worker"),
    "LGBMModelMetadata": (".service", "LGBMModelMetadata"),
    "LGBMTrainConfig": (".service", "LGBMTrainConfig"),
    "evaluate_classification": (".service", "evaluate_classification"),
    "load_lgbm_bundle": (".service", "load_lgbm_bundle"),
    "metadata_path_for": (".service", "metadata_path_for"),
    "predict_lgbm": (".service", "predict_lgbm"),
    "save_lgbm_bundle": (".service", "save_lgbm_bundle"),
    "train_lgbm": (".service", "train_lgbm"),
}

__all__ = sorted(_LAZY_EXPORTS)


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr_name = target
    module = importlib.import_module(module_name, __name__)
    value = getattr(module, attr_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))

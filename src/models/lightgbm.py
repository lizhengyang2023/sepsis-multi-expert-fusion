from __future__ import annotations

from typing import Any
import numpy as np


LGBM_PARAMS: dict[str, Any] = {
    "colsample_bytree": 0.5884702388447466,
    "max_depth": 6,
    "min_child_samples": 173,
    "min_child_weight": 35,
    "num_leaves": 41,
    "reg_alpha": 100,
    "reg_lambda": 20,
    "subsample": 0.47787093191983526,
    "verbosity": -1,
}


LGBM_CONFIGS: dict[str, dict[str, Any]] = {
    "cv100": {"n_estimators": 100, "learning_rate": 0.1},
    "submission1000": {"n_estimators": 1000, "learning_rate": 0.013},
}


def make_forecast_model(config_name: str = "submission1000", *, n_jobs: int = 8):
    """Construct the LightGBM regressor for the hourly utility difference."""


    if config_name not in LGBM_CONFIGS:
        raise KeyError(f"Unknown configuration {config_name!r}; choices: {', '.join(LGBM_CONFIGS)}")
    extra = LGBM_CONFIGS[config_name]
    try:
        from lightgbm import LGBMRegressor
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "Install LightGBM using requirements.txt."
        ) from exc
    return "lightgbm", LGBMRegressor(n_jobs=n_jobs, **LGBM_PARAMS, **extra)


def exact_utility_threshold(
    scores: np.ndarray,
    delta_u: np.ndarray,
    *,
    lower: float = -0.2,
    upper: float = 0.2,
) -> tuple[float, float]:
    """Find the threshold that maximizes the sum of source-hospital alert utility gains."""


    scores = np.asarray(scores, dtype=np.float64)
    delta = np.asarray(delta_u, dtype=np.float64)
    denominator = float(np.maximum(delta, 0.0).sum(dtype=np.float64))
    if denominator <= 0:
        return 0.0, 0.0
    base = float(delta[scores > upper].sum(dtype=np.float64))
    eligible = (scores <= upper) & (scores > lower)
    if not np.any(eligible):
        tau = float(np.clip(np.median(scores), lower, upper))
        proxy = float(delta[scores > tau].sum(dtype=np.float64) / denominator)
        return tau, proxy
    values = scores[eligible]
    gains = delta[eligible]
    order = np.argsort(values)[::-1]
    values = values[order]
    gains = gains[order]
    cumulative = np.cumsum(gains, dtype=np.float64)
    group_ends = np.r_[np.flatnonzero(values[1:] != values[:-1]), values.shape[0] - 1]
    utilities = base + cumulative[group_ends]
    best_group = int(np.argmax(utilities))
    best_value = float(values[int(group_ends[best_group])])
    threshold = float(np.nextafter(best_value, -np.inf))
    threshold = max(lower, min(upper, threshold))
    return threshold, float(utilities[best_group] / denominator)

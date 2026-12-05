from __future__ import annotations

import numpy as np
from data.physionet2019.constants import DYNAMIC_COLS
from governance.types import QualityVector


KEY_VARIABLES: tuple[str, ...] = ("HR", "MAP", "Resp", "Lactate", "WBC")


KEY_LAB_STALE_VARS: tuple[str, ...] = ("Lactate", "WBC", "Creatinine", "Platelets")


KEY_INDICES: tuple[int, ...] = tuple(DYNAMIC_COLS.index(name) for name in KEY_VARIABLES)


STALE_LAB_INDICES: tuple[int, ...] = tuple(DYNAMIC_COLS.index(name) for name in KEY_LAB_STALE_VARS)


LOOKBACK_MISSING = 24


RECENT_COMPLETE_HOURS = 8


STALE_HOURS = 8.0


def _window_missing_rate(mask: np.ndarray, end_idx: int, *, lookback: int = LOOKBACK_MISSING) -> float:
    """Return zero missingness on admission and otherwise use the available trailing window."""


    t = int(end_idx) + 1
    if t <= 1:
        return 0.0
    eff = min(t, int(lookback))
    start = max(0, end_idx - eff + 1)
    window = mask[start : end_idx + 1]
    return float(1.0 - window.mean())


def _q_complete(mask: np.ndarray, end_idx: int) -> float:
    start = max(0, end_idx - RECENT_COMPLETE_HOURS + 1)
    window = mask[start : end_idx + 1]
    if window.size == 0:
        return 0.0
    key_obs = window[:, KEY_INDICES] > 0.5
    return float(key_obs.any(axis=0).mean())


def _q_stale(mask: np.ndarray, delta_t: np.ndarray, end_idx: int) -> float:
    """Measure staleness only among previously observed labs. Return zero when no lab has been observed."""


    dt = delta_t[end_idx, STALE_LAB_INDICES]
    if dt.size == 0:
        return 0.0
    ever = mask[: end_idx + 1, STALE_LAB_INDICES].sum(axis=0) > 0.5
    if not np.any(ever):
        return 0.0
    stale = np.clip(dt[ever] / STALE_HOURS, 0.0, 1.0)
    return float(stale.mean())


def compute_quality_vector(
    mask: np.ndarray,
    delta_t: np.ndarray,
    hour_idx: int,
) -> QualityVector:
    """Compute q_t at causal hour index ``hour_idx`` (0-based)."""
    q_missing = _window_missing_rate(mask, hour_idx)
    return QualityVector(
        q_complete=_q_complete(mask, hour_idx),
        q_missing=q_missing,
        q_stale=_q_stale(mask, delta_t, hour_idx),
    )

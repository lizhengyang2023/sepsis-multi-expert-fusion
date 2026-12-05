"""276-d signature view, computed per stay.

Column order matches the champion feature store. The 15 log-signature columns
use the three channels selected for the experiment. Moments, sampling increments and rolling extrema are
computed here; nothing is sliced out of a prebuilt ``X.npy``.
"""

from __future__ import annotations

import numpy as np

from features.columns import BASE_COLS, COUNT_COLS, ROLLING_VITALS, TIME_COL

WIDTH = 276
MOMENT_LOOKBACK = 7
SIGNATURE_LOOKBACK = 7
COUNT_LOOKBACK = 8
ROLLING_LOOKBACK = 5
ROLLING_MIN_PERIODS = 2

_BASE_INDEX = {name: index for index, name in enumerate(BASE_COLS)}


def feature_names() -> list[str]:
    counted = [f"{name}_count" for name in COUNT_COLS]
    derived = ["ShockIndex", "BUN/CR", "SaO2/FiO2", "SOFA", "SOFA_deterioration"]
    frame = list(BASE_COLS) + counted + derived
    names = list(frame)
    names += [f"cntxhrs_{index}" for index in range(1, len(COUNT_COLS) + 1)]
    for order in (2, 3):
        names += [f"{column}_moment_{order}" for column in frame]
    names += [f"Signatures_{index}" for index in range(1, 16)]
    names += [f"{column}_max" for column in ROLLING_VITALS]
    names += [f"{column}_min" for column in ROLLING_VITALS]
    if len(names) != WIDTH:
        raise RuntimeError(f"signature names {len(names)} != {WIDTH}")
    return names


def _forward_fill(values: np.ndarray) -> np.ndarray:
    out = np.empty_like(values)
    last = np.full(values.shape[1], np.nan)
    for t in range(values.shape[0]):
        seen = np.isfinite(values[t])
        last[seen] = values[t, seen]
        out[t] = last
    return out


def _sofa(platelets, bilirubin, mean_ap, creatinine) -> np.ndarray:
    sofa = np.zeros(platelets.shape[0], dtype=np.float64)
    sofa[(100 <= platelets) & (platelets < 150)] += 1
    sofa[(50 <= platelets) & (platelets < 100)] += 2
    sofa[(20 <= platelets) & (platelets < 50)] += 3
    sofa[platelets < 20] += 4
    sofa[(1.2 <= bilirubin) & (bilirubin <= 1.9)] += 1
    sofa[(1.9 < bilirubin) & (bilirubin <= 5.9)] += 2
    sofa[(5.9 < bilirubin) & (bilirubin <= 11.9)] += 3
    sofa[bilirubin > 11.9] += 4
    sofa[mean_ap < 70] += 1
    sofa[(1.2 <= creatinine) & (creatinine <= 1.9)] += 1
    sofa[(1.9 < creatinine) & (creatinine <= 3.4)] += 2
    sofa[(3.4 < creatinine) & (creatinine <= 4.9)] += 3
    sofa[creatinine > 4.9] += 4
    return sofa


def _deterioration(sofa: np.ndarray) -> np.ndarray:
    previous = np.full((sofa.shape[0], 23), np.nan)
    for lag in range(1, 24):
        if lag < sofa.shape[0]:
            previous[lag:, lag - 1] = sofa[:-lag]
    finite = np.isfinite(previous)
    lowest = np.full(sofa.shape[0], np.nan)
    has_history = finite.any(axis=1)
    if np.any(has_history):
        lowest[has_history] = np.min(np.where(finite[has_history], previous[has_history], np.inf), axis=1)
    change = sofa - lowest
    change[change < 0] = 0
    return change


def _fixed_windows(values: np.ndarray, lookback: int) -> np.ndarray:
    """Pad with the first row, then return windows of length ``lookback + 1``."""
    if values.ndim == 1:
        values = values[:, None]
    padding = np.repeat(values[:1], lookback, axis=0)
    data = np.concatenate([padding, values], axis=0)
    return np.lib.stride_tricks.sliding_window_view(data, lookback + 1, axis=0)


def _moments(frame: np.ndarray) -> np.ndarray:
    windows = _fixed_windows(frame, MOMENT_LOOKBACK)
    invalid = np.isnan(windows).any(axis=2)
    safe = np.where(invalid[:, :, None], 0.0, windows)
    center = windows - safe.mean(axis=2, keepdims=True)
    blocks = []
    for order in (2, 3):
        moment = (center ** order).sum(axis=2) / (windows.shape[2] - 1)
        moment[invalid] = np.nan
        blocks.append(moment)
    return np.concatenate(blocks, axis=1)


def _count_increment(counts: np.ndarray) -> np.ndarray:
    out = np.full(counts.shape, np.nan, dtype=np.float64)
    if counts.shape[0] >= COUNT_LOOKBACK:
        out[COUNT_LOOKBACK - 1 :] = counts[COUNT_LOOKBACK - 1 :] - counts[: 1 - COUNT_LOOKBACK]
    return out


def _rolling_minmax(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    hours, width = values.shape
    low = np.full((hours, width), np.nan)
    high = np.full((hours, width), np.nan)
    for t in range(hours):
        window = values[max(0, t - ROLLING_LOOKBACK + 1) : t + 1]
        finite = np.isfinite(window)
        enough = finite.sum(axis=0) >= ROLLING_MIN_PERIODS
        if not np.any(enough):
            continue
        masked = np.where(finite, window, np.inf)
        low[t, enough] = masked[:, enough].min(axis=0)
        masked = np.where(finite, window, -np.inf)
        high[t, enough] = masked[:, enough].max(axis=0)
    return high, low


def _lead_lag(path: np.ndarray) -> np.ndarray:
    path = np.asarray(path, dtype=np.float64).reshape(-1, 1)
    duplicated = np.repeat(path, 2, axis=0)
    return np.concatenate([duplicated[1:], duplicated[:-1]], axis=1)


def _chen_signature(path: np.ndarray) -> np.ndarray:
    signature = np.zeros(15, dtype=np.float64)
    signature[0] = 1.0
    for index in range(1, len(path)):
        dx = path[index] - path[index - 1]
        increment = np.zeros(15, dtype=np.float64)
        increment[0] = 1.0
        increment[1] = dx[0]
        increment[2] = dx[1]
        increment[3] = dx[0] * dx[0] / 2.0
        increment[4] = dx[0] * dx[1] / 2.0
        increment[5] = dx[1] * dx[0] / 2.0
        increment[6] = dx[1] * dx[1] / 2.0
        increment[7] = dx[0] ** 3 / 6.0
        increment[8] = dx[0] * dx[0] * dx[1] / 6.0
        increment[9] = dx[0] * dx[1] * dx[0] / 6.0
        increment[10] = dx[0] * dx[1] * dx[1] / 6.0
        increment[11] = dx[1] * dx[0] * dx[0] / 6.0
        increment[12] = dx[1] * dx[0] * dx[1] / 6.0
        increment[13] = dx[1] * dx[1] * dx[0] / 6.0
        increment[14] = dx[1] ** 3 / 6.0
        nxt = np.zeros(15, dtype=np.float64)
        nxt[0] = 1.0
        nxt[1] = signature[0] * increment[1] + signature[1] * increment[0]
        nxt[2] = signature[0] * increment[2] + signature[2] * increment[0]
        nxt[3] = signature[0] * increment[3] + signature[1] * increment[1] + signature[3] * increment[0]
        nxt[4] = signature[0] * increment[4] + signature[1] * increment[2] + signature[4] * increment[0]
        nxt[5] = signature[0] * increment[5] + signature[2] * increment[1] + signature[5] * increment[0]
        nxt[6] = signature[0] * increment[6] + signature[2] * increment[2] + signature[6] * increment[0]
        nxt[7] = (
            signature[0] * increment[7] + signature[1] * increment[3]
            + signature[3] * increment[1] + signature[7] * increment[0]
        )
        nxt[8] = (
            signature[0] * increment[8] + signature[1] * increment[4]
            + signature[3] * increment[2] + signature[8] * increment[0]
        )
        nxt[9] = (
            signature[0] * increment[9] + signature[1] * increment[5]
            + signature[4] * increment[1] + signature[9] * increment[0]
        )
        nxt[10] = (
            signature[0] * increment[10] + signature[1] * increment[6]
            + signature[4] * increment[2] + signature[10] * increment[0]
        )
        nxt[11] = (
            signature[0] * increment[11] + signature[2] * increment[3]
            + signature[5] * increment[1] + signature[11] * increment[0]
        )
        nxt[12] = (
            signature[0] * increment[12] + signature[2] * increment[4]
            + signature[5] * increment[2] + signature[12] * increment[0]
        )
        nxt[13] = (
            signature[0] * increment[13] + signature[2] * increment[5]
            + signature[6] * increment[1] + signature[13] * increment[0]
        )
        nxt[14] = (
            signature[0] * increment[14] + signature[2] * increment[6]
            + signature[6] * increment[2] + signature[14] * increment[0]
        )
        signature = nxt
    return signature


def _log_signature(signature: np.ndarray) -> np.ndarray:
    s1, s2 = signature[1], signature[2]
    s12 = signature[4]
    s112, s121, s122 = signature[8], signature[9], signature[10]
    s211, s212, s221 = signature[11], signature[12], signature[13]
    return np.array([
        s1,
        s2,
        s12 - 0.5 * s1 * s2,
        (1.0 / 6.0) * s112 - (1.0 / 3.0) * s121 + (1.0 / 6.0) * s211,
        -(1.0 / 6.0) * s122 + (1.0 / 3.0) * s212 - (1.0 / 6.0) * s221,
    ])


def _path_log_signature(path: np.ndarray) -> np.ndarray:
    transformed = _lead_lag(path)
    finite = ~np.isnan(transformed).any(axis=1)
    if not np.any(finite):
        return np.zeros(5, dtype=np.float64)
    return _log_signature(_chen_signature(transformed[finite]))


def _signatures(frame: np.ndarray, names: list[str], signature_columns) -> np.ndarray:
    blocks = []
    for name in signature_columns:
        series = frame[:, names.index(name)]
        windows = _fixed_windows(series, SIGNATURE_LOOKBACK)[:, 0, :]
        blocks.append(np.vstack([_path_log_signature(window) for window in windows]))
    return np.concatenate(blocks, axis=1)


def build(frame, signature_columns) -> np.ndarray:
    """Build one stay from its original table, with unmeasured cells as NaN."""
    measured = frame[BASE_COLS].to_numpy(dtype=np.float64)
    present = np.isfinite(measured)
    counts = np.cumsum(present[:, [_BASE_INDEX[name] for name in COUNT_COLS]], axis=0)
    carried = _forward_fill(measured)
    shock = carried[:, _BASE_INDEX["HR"]] / carried[:, _BASE_INDEX["SBP"]]
    bun_cr = carried[:, _BASE_INDEX["BUN"]] / carried[:, _BASE_INDEX["Creatinine"]]
    oxygenation = carried[:, _BASE_INDEX["SaO2"]] / carried[:, _BASE_INDEX["FiO2"]]
    sofa = _sofa(
        carried[:, _BASE_INDEX["Platelets"]],
        carried[:, _BASE_INDEX["Bilirubin_total"]],
        carried[:, _BASE_INDEX["MAP"]],
        carried[:, _BASE_INDEX["Creatinine"]],
    )
    derived = np.column_stack([shock, bun_cr, oxygenation, sofa, _deterioration(sofa)])
    base = np.concatenate([carried, counts, derived], axis=1)
    names = list(BASE_COLS) + [f"{name}_count" for name in COUNT_COLS] + [
        "ShockIndex", "BUN/CR", "SaO2/FiO2", "SOFA", "SOFA_deterioration",
    ]
    los = carried[:, _BASE_INDEX[TIME_COL]]
    rates = counts / los[:, None]
    current = np.concatenate([carried, rates, derived], axis=1)
    vital_index = [_BASE_INDEX[name] for name in ROLLING_VITALS]
    high, low = _rolling_minmax(carried[:, vital_index])
    view = np.concatenate([
        current,
        _count_increment(counts),
        _moments(base),
        _signatures(base, names, signature_columns),
        high,
        low,
    ], axis=1)
    if view.shape[1] != WIDTH:
        raise RuntimeError(f"signature width {view.shape[1]} != {WIDTH}")
    return view.astype(np.float32)

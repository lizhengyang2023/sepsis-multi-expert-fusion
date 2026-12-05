from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from data.physionet2019.constants import DYNAMIC_COLS, LAB_COLS, STATIC_COLS
from data.physionet2019.records import PatientRecord
from features.tabular import partial_sofa_scores


RULE_DIM = 4  # PartialSOFA: current / 24h min / 24h max / det≥2 (tree features, not a second predictor)


ROLLING_VITALS: tuple[str, ...] = ("HR", "O2Sat", "Temp", "SBP", "MAP", "DBP", "Resp")


ROLLING_INDICES: tuple[int, ...] = tuple(DYNAMIC_COLS.index(name) for name in ROLLING_VITALS)


HR_IDX = DYNAMIC_COLS.index("HR")


SBP_IDX = DYNAMIC_COLS.index("SBP")


BUN_IDX = DYNAMIC_COLS.index("BUN")


CREATININE_IDX = DYNAMIC_COLS.index("Creatinine")


SAO2_IDX = DYNAMIC_COLS.index("SaO2")


FIO2_IDX = DYNAMIC_COLS.index("FiO2")


N_DYNAMIC = len(DYNAMIC_COLS)


N_STATIC = len(STATIC_COLS)


N_CURRENT = N_DYNAMIC + N_STATIC + 1  # + ICULOS


LOOKBACK_MINMAX = 5


LOOKBACK_SOFA_DET = 23


LOOKBACK_RECENT = 8


LOOKBACK_RULE = 24


MIN_PERIODS_MINMAX = 2


LAB_COL_MASK = np.array([name in LAB_COLS for name in DYNAMIC_COLS], dtype=bool)


def stay_level_feature_names(
    *,
    include_counts: bool = True,
    include_rule: bool = True,
    include_mask_delta: bool = False,
    include_channel_b: bool = False,
) -> list[str]:
    names = list(DYNAMIC_COLS) + list(STATIC_COLS) + ["ICULOS"]
    names.extend(["ShockIndex", "BUN/CR", "SaO2/FiO2", "SOFA", "SOFA_deterioration"])
    names.extend(f"{name}_max" for name in ROLLING_VITALS)
    names.extend(f"{name}_min" for name in ROLLING_VITALS)
    if include_counts:
        names.extend(f"{name}_count_rate" for name in DYNAMIC_COLS)
        names.extend(f"cnt8h_{name}" for name in DYNAMIC_COLS)
    if include_mask_delta:
        names.extend(f"mask_{name}" for name in DYNAMIC_COLS)
        names.extend(f"dt_{name}" for name in DYNAMIC_COLS)
    if include_channel_b:
        names.extend(f"b_{name}" for name in DYNAMIC_COLS)
    if include_rule:
        names.extend(["rule_sofa", "rule_sofa_min24", "rule_sofa_max24", "rule_sofa_det_ge2"])
    return names


@dataclass(frozen=True)
class StayLevelBundle:
    """Hour-aligned stay-level matrix for one patient (hours 0..T-1, causal)."""

    X: np.ndarray
    missing_rate: np.ndarray
    names: tuple[str, ...]


def _forward_fill(values: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Carry last observation forward. Observed cells keep the raw value.

    Never-observed variables stay NaN (not 0). ``values`` may contain the
    channel-A sentinel wherever ``mask==0``; those sentinels are ignored.
    """
    t_len, n_dyn = values.shape
    out = np.full((t_len, n_dyn), np.nan, dtype=np.float32)
    last = np.full(n_dyn, np.nan, dtype=np.float64)
    for t in range(t_len):
        observed = mask[t] > 0.5
        if np.any(observed):
            last[observed] = values[t, observed]
        out[t] = last.astype(np.float32)
    return out


def _safe_div(num: np.ndarray, den: np.ndarray) -> np.ndarray:
    out = np.full(num.shape, np.nan, dtype=np.float32)
    ok = np.isfinite(num) & np.isfinite(den) & (np.abs(den) > 1e-12)
    out[ok] = (num[ok] / den[ok]).astype(np.float32)
    return out


def _rolling_minmax(series: np.ndarray, *, window: int, min_periods: int) -> tuple[np.ndarray, np.ndarray]:
    t_len = series.shape[0]
    out_min = np.full(t_len, np.nan, dtype=np.float32)
    out_max = np.full(t_len, np.nan, dtype=np.float32)
    for t in range(t_len):
        sl = series[max(0, t - window + 1) : t + 1]
        finite = sl[np.isfinite(sl)]
        if finite.size >= min_periods:
            out_min[t] = float(finite.min())
            out_max[t] = float(finite.max())
    return out_min, out_max


def _sofa_deterioration(sofa: np.ndarray, lookback: int = LOOKBACK_SOFA_DET) -> np.ndarray:
    """current − min(previous ``lookback`` hours), clip negatives to 0."""
    t_len = sofa.shape[0]
    out = np.zeros(t_len, dtype=np.float32)
    for t in range(t_len):
        if t == 0:
            continue
        prev = sofa[max(0, t - lookback) : t]
        out[t] = max(0.0, float(sofa[t] - prev.min()))
    return out


def _rule_from_sofa(sofa: np.ndarray, lookback: int = LOOKBACK_RULE) -> np.ndarray:
    """Coordinator Rule: PartialSOFA current / 24h min / 24h max / det≥2."""
    t_len = sofa.shape[0]
    out = np.zeros((t_len, RULE_DIM), dtype=np.float32)
    for t in range(t_len):
        sl = sofa[max(0, t - lookback + 1) : t + 1]
        current = float(sofa[t])
        wmin = float(sl.min())
        wmax = float(sl.max())
        det = 1.0 if (current - wmin) >= 2.0 else 0.0
        out[t] = (current, wmin, wmax, det)
    return out


def _window_missing_rate(mask: np.ndarray, lookback: int = LOOKBACK_RULE) -> np.ndarray:
    t_len = mask.shape[0]
    out = np.empty(t_len, dtype=np.float32)
    for t in range(t_len):
        sl = mask[max(0, t - lookback + 1) : t + 1]
        out[t] = float(1.0 - sl.mean())
    return out


def _never_observed_yet(mask: np.ndarray) -> np.ndarray:
    """True at (t, j) iff variable j has no observation in hours 0..t."""
    return np.cumsum((mask > 0.5).astype(np.int32), axis=0) == 0


def _channel_b_block(
    mask: np.ndarray,
    missing_rate: np.ndarray,
    medians: np.ndarray,
    *,
    lab_only: bool,
    missing_off: float,
) -> np.ndarray:
    """Fill remaining A-NaN slots with frozen A-train medians; gate empty windows."""
    values = np.asarray(medians, dtype=np.float32).reshape(-1)
    if values.shape[0] != N_DYNAMIC:
        raise ValueError(f"channel_b_medians must have length {N_DYNAMIC}, got {values.shape}")
    if lab_only:
        values = np.where(LAB_COL_MASK, values, np.nan).astype(np.float32)
    never = _never_observed_yet(mask)
    block = np.where(never, values[None, :], np.nan).astype(np.float32)
    if missing_off is not None:
        block[missing_rate >= float(missing_off)] = np.nan
    return block


def build_stay_level_features(
    record: PatientRecord,
    *,
    include_counts: bool = True,
    include_rule: bool = True,
    include_mask_delta: bool = False,
    include_channel_b: bool = False,
    channel_b_medians: np.ndarray | None = None,
    channel_b_completer: object | None = None,
    channel_b_lab_only: bool = False,
    missing_off: float = 0.95,
    filled_dynamic: np.ndarray | None = None,
) -> StayLevelBundle:
    """Build native or completion features. Completed values replace forward-filled measurements, while counts and gaps still come from the original mask."""


    values = np.asarray(record.values)
    mask = np.asarray(record.mask)
    t_len = values.shape[0]
    if filled_dynamic is None:
        filled = _forward_fill(values, mask)
    else:
        filled = np.asarray(filled_dynamic, dtype=np.float32)
        if filled.shape != (t_len, N_DYNAMIC):
            raise ValueError(
                f"filled_dynamic shape {filled.shape} != expected {(t_len, N_DYNAMIC)}"
            )
        # Identity: never overwrite raw observations
        obs = mask > 0.5
        filled = filled.copy()
        filled[obs] = values[obs]
    filled_mask = np.isfinite(filled).astype(np.float32)
    missing_rate = _window_missing_rate(mask)

    current = np.empty((t_len, N_CURRENT), dtype=np.float32)
    current[:, :N_DYNAMIC] = filled
    static = np.asarray(record.static, dtype=np.float32).reshape(1, N_STATIC)
    current[:, N_DYNAMIC : N_DYNAMIC + N_STATIC] = static
    current[:, -1] = np.asarray(record.icu_los, dtype=np.float32)

    shock = _safe_div(filled[:, HR_IDX], filled[:, SBP_IDX])
    bun_cr = _safe_div(filled[:, BUN_IDX], filled[:, CREATININE_IDX])
    fio2 = filled[:, FIO2_IDX]
    fio2_frac = np.where(np.isfinite(fio2) & (fio2 > 1.0), fio2 / 100.0, fio2)
    sao2_fio2 = _safe_div(filled[:, SAO2_IDX], fio2_frac.astype(np.float32))
    sofa_comp = partial_sofa_scores(np.where(np.isfinite(filled), filled, np.nan), filled_mask)
    sofa = sofa_comp.sum(axis=1).astype(np.float32)
    sofa_det = _sofa_deterioration(sofa)
    derived = np.stack([shock, bun_cr, sao2_fio2, sofa, sofa_det], axis=1)

    rolling_max = np.empty((t_len, len(ROLLING_VITALS)), dtype=np.float32)
    rolling_min = np.empty((t_len, len(ROLLING_VITALS)), dtype=np.float32)
    for j, idx in enumerate(ROLLING_INDICES):
        rmin, rmax = _rolling_minmax(
            filled[:, idx], window=LOOKBACK_MINMAX, min_periods=MIN_PERIODS_MINMAX
        )
        rolling_min[:, j] = rmin
        rolling_max[:, j] = rmax

    parts = [current, derived, rolling_max, rolling_min]

    if include_counts:
        observed = (mask > 0.5).astype(np.float32)
        cumcount = np.cumsum(observed, axis=0)
        iculos = np.asarray(record.icu_los, dtype=np.float32)
        iculos_safe = np.where(iculos > 0, iculos, np.nan)
        rates = cumcount / iculos_safe[:, None]
        recent = cumcount.copy()
        if t_len > LOOKBACK_RECENT:
            recent[LOOKBACK_RECENT:] = cumcount[LOOKBACK_RECENT:] - cumcount[:-LOOKBACK_RECENT]
        parts.extend([rates.astype(np.float32), recent.astype(np.float32)])

    if include_mask_delta:
        delta_t = np.asarray(record.delta_t, dtype=np.float32)
        if delta_t.shape != mask.shape:
            raise RuntimeError(f"{record.patient_id}: delta_t {delta_t.shape} != mask {mask.shape}")
        parts.append(mask.astype(np.float32))
        parts.append(delta_t)

    if include_channel_b:
        if channel_b_completer is not None:
            block = np.asarray(channel_b_completer.complete(record), dtype=np.float32)
            if block.shape != (t_len, N_DYNAMIC):
                raise ValueError(
                    f"channel B completer returned {block.shape}, expected {(t_len, N_DYNAMIC)}"
                )
            if channel_b_lab_only:
                block = np.where(LAB_COL_MASK[None, :], block, np.nan).astype(np.float32)
            if missing_off is not None:
                block = block.copy()
                block[missing_rate >= float(missing_off)] = np.nan
            parts.append(block)
        else:
            if channel_b_medians is None:
                raise ValueError(
                    "include_channel_b=True requires channel_b_medians or channel_b_completer"
                )
            parts.append(
                _channel_b_block(
                    mask,
                    missing_rate,
                    channel_b_medians,
                    lab_only=channel_b_lab_only,
                    missing_off=missing_off,
                )
            )

    if include_rule:
        parts.append(_rule_from_sofa(sofa))

    X = np.concatenate(parts, axis=1).astype(np.float32, copy=False)
    names = tuple(
        stay_level_feature_names(
            include_counts=include_counts,
            include_rule=include_rule,
            include_mask_delta=include_mask_delta,
            include_channel_b=include_channel_b,
        )
    )
    if X.shape[1] != len(names):
        raise RuntimeError(f"stay-level width {X.shape[1]} != names {len(names)}")
    return StayLevelBundle(X=X, missing_rate=missing_rate, names=names)

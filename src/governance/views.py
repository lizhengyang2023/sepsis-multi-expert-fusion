from __future__ import annotations

import numpy as np
from data.physionet2019.records import PatientRecord
from features.stay_level import LOOKBACK_RECENT


def build_obsproc_matrix(record: PatientRecord) -> np.ndarray:
    """Full stay matrix (T, 136): mask | delta_t | count_rate | cnt8h."""
    mask = np.asarray(record.mask, dtype=np.float32)
    delta_t = np.asarray(record.delta_t, dtype=np.float32)
    t_len = mask.shape[0]
    observed = (mask > 0.5).astype(np.float32)
    cumcount = np.cumsum(observed, axis=0)
    iculos = np.asarray(record.icu_los, dtype=np.float32)
    iculos_safe = np.where(iculos > 0, iculos, np.nan)
    rates = (cumcount / iculos_safe[:, None]).astype(np.float32)
    recent = cumcount.copy()
    if t_len > LOOKBACK_RECENT:
        recent[LOOKBACK_RECENT:] = cumcount[LOOKBACK_RECENT:] - cumcount[:-LOOKBACK_RECENT]
    return np.concatenate([mask, delta_t, rates, recent.astype(np.float32)], axis=1)

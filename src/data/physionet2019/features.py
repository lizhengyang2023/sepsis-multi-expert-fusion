from __future__ import annotations

import numpy as np
import pandas as pd
from data.physionet2019.constants import DYNAMIC_COLS, MISSING_SENTINEL, STATIC_COLS, TIME_COL, LABEL_COL


def dataframe_to_channel_a(
    df: pd.DataFrame,
    *,
    missing_sentinel: float = MISSING_SENTINEL,
) -> dict[str, np.ndarray]:
    """Build channel-A arrays from one patient table.

    Parameters
    ----------
    df:
        Official PSV columns; rows must be ordered by ``ICULOS``.
    missing_sentinel:
        Value written into ``values`` wherever ``mask==0``.
        Real observations are never overwritten.

    Returns
    -------
    dict with keys values, mask, delta_t, static, icu_los, labels.
    """
    dyn = df[DYNAMIC_COLS]
    observed = dyn.notna().to_numpy(dtype=np.float32)
    raw = dyn.to_numpy(dtype=np.float64)
    values = np.where(observed > 0, raw, missing_sentinel).astype(np.float32)
    delta_t = compute_delta_t(observed)

    static = df[STATIC_COLS].iloc[0].to_numpy(dtype=np.float32)
    # Unit1/Unit2/HospAdmTime may be NaN for some patients; keep as NaN in static.
    icu_los = df[TIME_COL].to_numpy(dtype=np.float32)
    labels = df[LABEL_COL].to_numpy(dtype=np.float32)

    return {
        "values": values,
        "mask": observed,
        "delta_t": delta_t,
        "static": static,
        "icu_los": icu_los,
        "labels": labels,
    }


def compute_delta_t(mask: np.ndarray) -> np.ndarray:
    """Hours since last *true* observation per variable.

    Convention (aligned with missingness-aware ICU baselines):
    - if variable j is observed at hour t → ``Δt[t, j] = 0``
    - else → hours since previous observation; if never observed → ``t + 1``
    """
    if mask.ndim != 2:
        raise ValueError(f"mask must be 2-D, got shape {mask.shape}")
    t_len, n_vars = mask.shape
    delta = np.zeros((t_len, n_vars), dtype=np.float32)
    last = np.full(n_vars, -1, dtype=np.int32)

    for t in range(t_len):
        never = last < 0
        delta[t] = np.where(never, float(t + 1), float(t) - last.astype(np.float32))
        observed = mask[t] > 0.5
        delta[t, observed] = 0.0
        last[observed] = t

    return delta

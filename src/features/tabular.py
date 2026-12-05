from __future__ import annotations

import numpy as np
from data.physionet2019.constants import DYNAMIC_COLS, VITAL_COLS


VITAL_INDICES = {name: i for i, name in enumerate(DYNAMIC_COLS) if name in VITAL_COLS}


MAP_IDX = VITAL_INDICES["MAP"]


CREATININE_IDX = DYNAMIC_COLS.index("Creatinine")


BILIRUBIN_TOTAL_IDX = DYNAMIC_COLS.index("Bilirubin_total")


PLATELETS_IDX = DYNAMIC_COLS.index("Platelets")


def partial_sofa_scores(values: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Compute PartialSOFA components for each hour in the window.

    Only the variables present in PhysioNet 2019 are used:
    - Respiratory: PaO2/FiO2 not directly available; proxy via SpO2/FiO2.
    - Coagulation: Platelets
    - Liver: Bilirubin_total
    - Cardiovascular: MAP
    - Renal: Creatinine
    Neurological (GCS) is unavailable and omitted.
    Returns shape (T, 5).
    """
    T = values.shape[0]
    # Platelets, Bilirubin, MAP, Creatinine are straightforward.
    platelets = values[:, PLATELETS_IDX]
    bilirubin = values[:, BILIRUBIN_TOTAL_IDX]
    map_val = values[:, MAP_IDX]
    creatinine = values[:, CREATININE_IDX]

    # SpO2/FiO2 proxy for respiratory (simplified table).
    # PaO2/FiO2 is not available; use SpO2/FiO2 ratio where both are present.
    sao2 = values[:, DYNAMIC_COLS.index("SaO2")]
    fio2 = values[:, DYNAMIC_COLS.index("FiO2")]
    spfio2 = np.where(
        (mask[:, DYNAMIC_COLS.index("SaO2")] > 0.5) & (mask[:, DYNAMIC_COLS.index("FiO2")] > 0.5),
        sao2 / (fio2 / 100.0 + 1e-9),
        np.nan,
    )

    def score_resp(ratio):
        if np.isnan(ratio):
            return 0
        if ratio >= 400:
            return 0
        if ratio >= 300:
            return 1
        if ratio >= 200:
            return 2
        if ratio >= 150:
            return 3
        return 4

    def score_platelets(v):
        if np.isnan(v):
            return 0
        if v >= 150:
            return 0
        if v >= 100:
            return 1
        if v >= 50:
            return 2
        if v >= 20:
            return 3
        return 4

    def score_bili(v):
        if np.isnan(v):
            return 0
        if v < 1.2:
            return 0
        if v < 2.0:
            return 1
        if v < 6.0:
            return 2
        if v < 12.0:
            return 3
        return 4

    def score_map(v):
        if np.isnan(v):
            return 0
        if v >= 70:
            return 0
        return 1  # higher levels require vasopressors, not in data

    def score_creat(v):
        if np.isnan(v):
            return 0
        if v < 1.2:
            return 0
        if v < 2.0:
            return 1
        if v < 3.5:
            return 2
        if v < 5.0:
            return 3
        return 4

    scores = np.zeros((T, 5), dtype=np.float32)
    for t in range(T):
        scores[t, 0] = score_resp(spfio2[t])
        scores[t, 1] = score_platelets(platelets[t])
        scores[t, 2] = score_bili(bilirubin[t])
        scores[t, 3] = score_map(map_val[t])
        scores[t, 4] = score_creat(creatinine[t])
    return scores

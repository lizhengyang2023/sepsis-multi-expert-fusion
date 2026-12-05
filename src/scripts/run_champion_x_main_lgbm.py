from __future__ import annotations

import numpy as np


def build_row_folds(ids: np.ndarray, labels: np.ndarray, n_splits: int = 5, seed: int = 3):
    """Champion A→B folds: np.random.seed (not Generator). Documented seed=3."""
    starts = np.r_[0, np.flatnonzero(ids[1:] != ids[:-1]) + 1]
    unique_ids = ids[starts]
    septic = np.maximum.reduceat(labels, starts) == 1
    one_ids = unique_ids[septic].copy()
    zero_ids = [value for value in unique_ids if value not in one_ids]
    np.random.seed(seed)
    np.random.shuffle(one_ids)
    val_ones = np.array_split(one_ids, n_splits)
    np.random.shuffle(zero_ids)
    val_zeros = np.array_split(np.asarray(zero_ids), n_splits)
    patient_fold = np.empty(unique_ids.shape[0], dtype=np.int8)
    details = []
    for fold, (ones, zeros) in enumerate(zip(val_ones, val_zeros)):
        validation_ids = np.concatenate([zeros, ones])
        positions = np.searchsorted(unique_ids, validation_ids)
        patient_fold[positions] = fold
        details.append(
            {
                "fold": fold,
                "validation_patients": int(validation_ids.shape[0]),
                "validation_septic_patients": int(ones.shape[0]),
            }
        )
    row_fold = patient_fold[np.searchsorted(unique_ids, ids)]
    return row_fold, details

from __future__ import annotations

import numpy as np
from data.physionet2019.records import PatientRecord
from features.completion_view import build_completion_tree_bundle
from governance.views import build_obsproc_matrix


def impute_mask_matrix(record: PatientRecord, completed_dynamic: np.ndarray) -> np.ndarray:
    """(T, 34) flags: missing in raw mask but finite after completion (= imputed)."""
    mask = np.asarray(record.mask, dtype=np.float32)
    filled = np.asarray(completed_dynamic, dtype=np.float32)
    if filled.shape != mask.shape:
        raise ValueError(f"completed_dynamic {filled.shape} != mask {mask.shape}")
    imputed = (mask < 0.5) & np.isfinite(filled)
    return imputed.astype(np.float32)


def trust_matrix(
    record: PatientRecord,
    completed_dynamic: np.ndarray,
    disagree: np.ndarray,
) -> np.ndarray:
    """(T, 34) trust = impute_mask × |hist−feat| (disagree in completer z-space).

    Observed or never-filled cells → 0; imputed cells → non-negative disagreement.
    """
    imp = impute_mask_matrix(record, completed_dynamic)
    d = np.asarray(disagree, dtype=np.float32)
    if d.shape != imp.shape:
        raise ValueError(f"disagree {d.shape} != impute_mask {imp.shape}")
    d = np.nan_to_num(d, nan=0.0, posinf=0.0, neginf=0.0)
    d = np.maximum(d, 0.0)
    return (imp * d).astype(np.float32)


def build_comp_obs_matrix(
    record: PatientRecord,
    completed_dynamic: np.ndarray,
    *,
    disagree: np.ndarray | None = None,
    include_counts: bool = False,
    include_rule: bool = True,
) -> np.ndarray:
    """Full-stay (T, 233) = completion_clinical | obsproc | trust.

    ``include_counts`` defaults to False: ObsProc already has count_rate/cnt8h.
    If ``disagree`` is None, falls back to binary impute_mask (legacy).
    """
    comp = build_completion_tree_bundle(
        record,
        completed_dynamic,
        include_counts=include_counts,
        include_rule=include_rule,
    ).X
    obs = build_obsproc_matrix(record)
    if disagree is None:
        trust = impute_mask_matrix(record, completed_dynamic)
    else:
        trust = trust_matrix(record, completed_dynamic, disagree)
    if comp.shape[0] != obs.shape[0] or obs.shape[0] != trust.shape[0]:
        raise ValueError(
            f"T mismatch: comp={comp.shape[0]} obs={obs.shape[0]} trust={trust.shape[0]}"
        )
    return np.concatenate([comp, obs, trust], axis=1).astype(np.float32)

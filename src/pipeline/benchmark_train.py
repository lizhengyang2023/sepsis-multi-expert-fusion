from __future__ import annotations

from typing import Any, Sequence
import numpy as np
from data.physionet2019.records import PatientRecord
from eval.official_utility import delta_u_from_labels
from experts.base import heuristic_uncertainty
from features.stay_level import _never_observed_yet, build_stay_level_features
from governance.quality import compute_quality_vector
from models.lightgbm import make_forecast_model
from router.strategies import RouterThresholds, apply_r1_signature_native_prior, filter_secondaries_for_completion, should_activate_completion, weighted_fuse


EXPERT_TREE = "tree"


EXPERT_CHAMPION = "champion"


EXPERT_COMP_OBS = "comp_obs"


def patient_row_folds(
    patient_ids: np.ndarray,
    labels: np.ndarray,
    *,
    n_splits: int,
    seed: int,
) -> np.ndarray:
    starts = np.r_[0, np.flatnonzero(patient_ids[1:] != patient_ids[:-1]) + 1]
    unique = patient_ids[starts]
    septic = np.maximum.reduceat(labels.astype(np.int32), starts) == 1
    one_ids = unique[septic].copy()
    zero_ids = unique[~septic].copy()
    rng = np.random.default_rng(seed)
    rng.shuffle(one_ids)
    rng.shuffle(zero_ids)
    val_ones = np.array_split(one_ids, n_splits)
    val_zeros = np.array_split(zero_ids, n_splits)
    pid_to_fold: dict[str, int] = {}
    for fold, (ones, zeros) in enumerate(zip(val_ones, val_zeros)):
        for pid in np.concatenate([zeros, ones]):
            pid_to_fold[str(pid)] = fold
    if len(pid_to_fold) != unique.shape[0]:
        raise RuntimeError("some patients were not assigned a fold")
    return np.array([pid_to_fold[str(pid)] for pid in patient_ids], dtype=np.int8)


def _stack_tree_and_meta(records: Sequence[PatientRecord]) -> dict[str, np.ndarray]:
    xs, labels, deltas, missing, pids = [], [], [], [], []
    q_missing, q_stale, q_complete, hour_t = [], [], [], []
    never_observed_rate: list[float] = []
    for rec in records:
        bundle = build_stay_level_features(
            rec,
            include_counts=True,
            include_rule=True,
            include_mask_delta=False,
            include_channel_b=False,
        )
        y = np.asarray(rec.labels, dtype=np.int32)
        t_len = y.shape[0]
        xs.append(bundle.X)
        labels.append(y)
        deltas.append(delta_u_from_labels(y))
        missing.append(bundle.missing_rate)
        pids.append(np.array([rec.patient_id] * t_len, dtype=object))
        never = _never_observed_yet(np.asarray(rec.mask))
        for t in range(t_len):
            q = compute_quality_vector(rec.mask, rec.delta_t, t)
            q_missing.append(q.q_missing)
            q_stale.append(q.q_stale)
            q_complete.append(q.q_complete)
            hour_t.append(int(rec.icu_los[t]) if rec.icu_los is not None else t + 1)
            never_observed_rate.append(float(never[t].mean()))
    return {
        "X_tree": np.concatenate(xs, axis=0),
        "labels": np.concatenate(labels, axis=0),
        "delta_u": np.concatenate(deltas, axis=0),
        "missing_rate": np.concatenate(missing, axis=0),
        "patient_id": np.concatenate(pids, axis=0),
        "q_missing": np.asarray(q_missing, dtype=np.float64),
        "q_stale": np.asarray(q_stale, dtype=np.float64),
        "q_complete": np.asarray(q_complete, dtype=np.float64),
        "hour_t": np.asarray(hour_t, dtype=np.int32),
        "never_observed_rate": np.asarray(never_observed_rate, dtype=np.float64),
    }


def _oof_lgbm(
    X: np.ndarray,
    y_delta: np.ndarray,
    row_fold: np.ndarray,
    *,
    config_name: str,
    nthread: int,
    n_splits: int,
) -> tuple[np.ndarray, Any]:
    oof = np.full(X.shape[0], np.nan, dtype=np.float64)
    for fold in range(n_splits):
        train_idx = np.flatnonzero(row_fold != fold)
        val_idx = np.flatnonzero(row_fold == fold)
        _, model = make_forecast_model(config_name, n_jobs=nthread)
        model.fit(X[train_idx], y_delta[train_idx])
        oof[val_idx] = model.predict(X[val_idx])
        del model
    if np.isnan(oof).any():
        raise RuntimeError("OOF incomplete")
    _, final = make_forecast_model(config_name, n_jobs=nthread)
    final.fit(X, y_delta)
    return oof, final


def _calibrate_one(bank: IsotonicScoreBank, eid: str, raw: float) -> float:
    if bank.is_fitted(eid):
        return bank.transform_raw(eid, raw)
    return float(1.0 / (1.0 + np.exp(-raw)))


def _fuse_uncertainty(
    calibrated: dict[str, float],
    uncertainties: dict[str, float],
) -> float:
    raw_w = {k: 1.0 / (uncertainties.get(k, 0.5) + 1e-3) for k in calibrated}
    s = float(sum(raw_w.values())) or 1.0
    weights = {k: v / s for k, v in raw_w.items()}
    return weighted_fuse(calibrated, weights)


def summarize_activation_rates(
    active_lists: Sequence[Sequence[str]],
    expert_ids: Sequence[str],
    *,
    primary: str = EXPERT_TREE,
) -> dict[str, Any]:
    """Summarize expert activation by hour."""
    n = len(active_lists)
    if n == 0:
        return {
            "n_hours": 0,
            "rate_by_expert": {e: 0.0 for e in expert_ids},
            "tree_only_rate": 0.0,
            "primary_only_rate": 0.0,
            "secondary_any_rate": 0.0,
            "mean_n_active": 0.0,
        }
    counts = {e: 0 for e in expert_ids}
    primary_only = 0
    n_active_sum = 0
    for active in active_lists:
        uniq = list(dict.fromkeys(active))
        for e in uniq:
            if e in counts:
                counts[e] += 1
        n_active_sum += len(uniq)
        if uniq == [primary]:
            primary_only += 1
    primary_only_rate = float(primary_only / n)

    tree_only_rate = (
        primary_only_rate if primary == EXPERT_TREE else float(
            sum(1 for a in active_lists if list(dict.fromkeys(a)) == [EXPERT_TREE]) / n
        )
    )
    return {
        "n_hours": int(n),
        "rate_by_expert": {e: float(counts[e] / n) for e in expert_ids},
        "tree_only_rate": tree_only_rate,
        "primary_only_rate": primary_only_rate,
        "secondary_any_rate": float(1.0 - primary_only_rate),
        "mean_n_active": float(n_active_sum / n),
    }


def _select_active_r1(
    s: dict[str, Any],
    thresholds: RouterThresholds,
    available: set[str],
    *,
    primary: str = EXPERT_TREE,
) -> list[str]:
    q_m = float(s["q_missing"])
    q_s = float(s["q_stale"])
    q_c = float(s["q_complete"])
    hour_t = int(s["hour_t"])
    never_rate = float(s.get("never_observed_rate", 0.0))
    active = [primary]
    native_with_signature = (
        primary == EXPERT_CHAMPION and EXPERT_TREE in available
    )
    if native_with_signature:
        active.append(EXPERT_TREE)
    high_missing = q_m >= thresholds.q_missing_high
    high_stale = q_s >= thresholds.q_stale_high
    early = hour_t <= thresholds.early_icu_hours
    low_complete = q_c < thresholds.q_complete_low
    if EXPERT_COMP_OBS in available and should_activate_completion(
        q_missing=q_m,
        q_stale=q_s,
        q_complete=q_c,
        never_observed_rate=never_rate,
        hour_t=hour_t,
        thresholds=thresholds,
        tree_quality_bad=low_complete or high_stale,
    ):
        active.append(EXPERT_COMP_OBS)
    if not high_missing and not high_stale and q_c >= 0.6 and not early:
        active = [primary]
        if native_with_signature:
            active.append(EXPERT_TREE)
    active = [e for e in dict.fromkeys(active) if e in available and e in s["raw_scores"]]
    if not active:
        active = [primary] if primary in s["raw_scores"] else list(s["raw_scores"].keys())[:1]
    return active


def _route_scores_r1(
    samples: Sequence[dict[str, Any]],
    bank: IsotonicScoreBank,
    thresholds: RouterThresholds,
    expert_ids: Sequence[str],
    *,
    primary: str = EXPERT_TREE,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Fuse scores using a quality gate and uncertainty weights."""
    out = np.empty(len(samples), dtype=np.float64)
    available = set(expert_ids)
    active_lists: list[list[str]] = []
    for i, s in enumerate(samples):
        q_m = float(s["q_missing"])
        q_s = float(s["q_stale"])
        active = _select_active_r1(s, thresholds, available, primary=primary)
        active_lists.append(active)
        cal = {e: _calibrate_one(bank, e, float(s["raw_scores"][e])) for e in active}
        unc_src = s.get("uncertainties") or {}
        unc = {
            e: float(unc_src[e])
            if e in unc_src
            else heuristic_uncertainty(q_m, float((s.get("coverages") or {}).get(e, 0.0)))
            for e in active
        }
        weights = {e: 1.0 / (unc[e] + 1e-3) for e in cal}
        high_stale = q_s >= thresholds.q_stale_high
        if high_stale and primary in cal:
            weights[primary] *= 0.7
            if EXPERT_COMP_OBS in weights:
                weights[EXPERT_COMP_OBS] *= 1.2
        elif q_m >= thresholds.q_missing_high and EXPERT_COMP_OBS in cal:
            weights[EXPERT_COMP_OBS] *= 1.15
        weights = apply_r1_signature_native_prior(weights, primary=primary)
        tot = float(sum(weights.values())) or 1.0
        weights = {k: v / tot for k, v in weights.items()}
        out[i] = weighted_fuse(cal, weights)
    return out, summarize_activation_rates(active_lists, expert_ids, primary=primary)


def _route_scores_r2(
    samples: Sequence[dict[str, Any]],
    bank: IsotonicScoreBank,
    thresholds: RouterThresholds,
    expert_ids: Sequence[str],
    *,
    primary: str = EXPERT_TREE,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Start with the primary expert and activate others when triggered."""
    out = np.empty(len(samples), dtype=np.float64)
    available = set(expert_ids)
    secondary_pool = [e for e in expert_ids if e != primary and e in available]
    active_lists: list[list[str]] = []
    for i, s in enumerate(samples):
        q_m = float(s["q_missing"])
        raw_pri = float(s["raw_scores"].get(primary, 0.0))
        p_pri = _calibrate_one(bank, primary, raw_pri)
        unc_src = s.get("uncertainties") or {}
        u_pri = float(
            unc_src.get(
                primary,
                heuristic_uncertainty(
                    q_m, float((s.get("coverages") or {}).get(primary, 0.0))
                ),
            )
        )
        need_more = (
            p_pri < thresholds.tree_trigger_low
            or u_pri >= thresholds.tree_uncertainty_high
            or q_m >= thresholds.q_missing_high
        )
        active = [primary]
        if need_more:
            secondaries = filter_secondaries_for_completion(
                [e for e in secondary_pool if e in s["raw_scores"]],
                q_missing=q_m,
                q_stale=float(s["q_stale"]),
                q_complete=float(s["q_complete"]),
                never_observed_rate=float(s.get("never_observed_rate", 0.0)),
                hour_t=int(s["hour_t"]),
                thresholds=thresholds,
                tree_quality_bad=True,
            )
            active = [primary] + secondaries
        active = [e for e in active if e in s["raw_scores"]]
        if not active:
            active = [primary] if primary in s["raw_scores"] else list(s["raw_scores"].keys())[:1]
        active_lists.append(active)
        cal = {e: _calibrate_one(bank, e, float(s["raw_scores"][e])) for e in active}
        unc = {
            e: float(unc_src[e])
            if e in unc_src
            else heuristic_uncertainty(q_m, float((s.get("coverages") or {}).get(e, 0.0)))
            for e in active
        }
        out[i] = _fuse_uncertainty(cal, unc)
    return out, summarize_activation_rates(active_lists, expert_ids, primary=primary)

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence
import numpy as np
from experts.contract import ExpertId


EARLY_ICU_HOURS = 12


def weighted_fuse(calibrated: dict[str, float], weights: dict[str, float]) -> float:
    if not calibrated:
        return 0.0
    w = {k: float(weights.get(k, 0.0)) for k in calibrated}
    s = float(sum(w.values()))
    if s <= 0:
        return float(np.mean(list(calibrated.values())))
    return float(sum(calibrated[k] * w[k] for k in calibrated) / s)


@dataclass
class RouterThresholds:
    """Prespecified thresholds for the rule-based fusion policies."""


    q_missing_high: float = 0.50
    q_stale_high: float = 0.50
    q_complete_low: float = 0.50
    early_icu_hours: int = EARLY_ICU_HOURS

    tree_trigger_low: float = 0.35
    tree_uncertainty_high: float = 0.60

    watch_disagreement: float = 0.25
    defer_disagreement: float = 0.45

    completion_never_max: float = 0.85
    completion_missing_red: float = 0.95

    gate_profile: str = "default"


def should_activate_completion(
    *,
    q_missing: float,
    q_stale: float,
    q_complete: float,
    never_observed_rate: float,
    hour_t: int,
    thresholds: RouterThresholds,
    tree_quality_bad: bool = False,
    disagreement: float | None = None,
) -> bool:
    """Activate completion for sparse or stale records with enough observed history."""


    thr = thresholds
    if float(q_missing) >= float(thr.completion_missing_red):
        return False
    if float(never_observed_rate) >= float(thr.completion_never_max):
        return False
    if float(never_observed_rate) >= 1.0 - 1e-12:
        return False

    early = int(hour_t) <= int(thr.early_icu_hours)
    high_missing = float(q_missing) >= float(thr.q_missing_high)
    high_stale = float(q_stale) >= float(thr.q_stale_high)
    low_complete = float(q_complete) < float(thr.q_complete_low)
    high_quality = (
        not high_missing
        and not high_stale
        and float(q_complete) >= 0.6
        and not early
    )
    big_disagreement = (
        disagreement is not None
        and float(disagreement) >= float(thr.watch_disagreement)
    )

    if high_quality and not tree_quality_bad and not big_disagreement:
        return False

    if high_missing:
        return True
    if low_complete or high_stale or tree_quality_bad:
        return True
    if big_disagreement:
        return True
    return False


def filter_secondaries_for_completion(
    secondaries: Sequence[str],
    *,
    q_missing: float,
    q_stale: float,
    q_complete: float,
    never_observed_rate: float,
    hour_t: int,
    thresholds: RouterThresholds,
    tree_quality_bad: bool = False,
    disagreement: float | None = None,
) -> list[str]:
    """Filter the completion expert using the current observation quality."""
    want = should_activate_completion(
        q_missing=q_missing,
        q_stale=q_stale,
        q_complete=q_complete,
        never_observed_rate=never_observed_rate,
        hour_t=hour_t,
        thresholds=thresholds,
        tree_quality_bad=tree_quality_bad,
        disagreement=disagreement,
    )
    out: list[str] = []
    for eid in secondaries:
        if eid == ExpertId.COMP_OBS.value and not want:
            continue
        out.append(eid)
    return out


R1_SIGNATURE_PRIOR_WEIGHT = 0.75


R1_NATIVE_PRIOR_WEIGHT = 0.25


def apply_r1_signature_native_prior(
    weights: dict[str, float],
    *,
    primary: str,
) -> dict[str, float]:
    """Apply the fixed S:N weight ratio while preserving their combined weight."""
    out = dict(weights)
    sid = ExpertId.CHAMPION.value
    nid = ExpertId.TREE.value
    if primary != sid or sid not in out or nid not in out:
        return out
    pair_mass = float(out[sid] + out[nid])
    out[sid] = pair_mass * R1_SIGNATURE_PRIOR_WEIGHT
    out[nid] = pair_mass * R1_NATIVE_PRIOR_WEIGHT
    return out


def _fit_logistic_coef(
    X: np.ndarray,
    y: np.ndarray,
    *,
    C: float = 1.0,
    max_iter: int = 1000,
    class_weight: str | dict[str, float] | None = "balanced",
    sample_weight: np.ndarray | None = None,
) -> np.ndarray:
    """Fit logistic stacking with an unpenalized intercept and append it to the coefficient vector."""


    from sklearn.linear_model import LogisticRegression

    y = np.asarray(y, dtype=np.float64).ravel()
    X = np.asarray(X, dtype=np.float64)
    if X.ndim != 2 or X.shape[0] != y.shape[0] or X.shape[1] < 2:
        raise ValueError(f"bad logistic design matrix: X={X.shape}, y={y.shape}")
    sw: np.ndarray | None = None
    if sample_weight is not None:
        sw = np.asarray(sample_weight, dtype=np.float64).ravel()
        if sw.shape[0] != y.shape[0]:
            raise ValueError(
                f"sample_weight length {sw.shape[0]} != y length {y.shape[0]}"
            )

    n_pos = float(y.sum())
    n_neg = float(len(y) - n_pos)
    if n_pos < 1 or n_neg < 1:
        coef = np.zeros(X.shape[1], dtype=np.float64)
        pi = float(np.clip(y.mean() if len(y) else 0.5, 1e-6, 1.0 - 1e-6))
        coef[-1] = float(np.log(pi / (1.0 - pi)))
        return coef

    clf = LogisticRegression(
        C=float(C),
        class_weight=class_weight,
        max_iter=int(max_iter),
        solver="lbfgs",
    )
    if sw is None:
        clf.fit(X[:, :-1], y.astype(np.int32))
    else:
        clf.fit(X[:, :-1], y.astype(np.int32), sample_weight=sw)
    return np.concatenate([clf.coef_.ravel(), clf.intercept_.ravel()]).astype(np.float64)

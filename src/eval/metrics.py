from __future__ import annotations

from typing import Any
import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import average_precision_score, brier_score_loss, precision_recall_curve, roc_auc_score, roc_curve
from eval.official_utility import evaluate_official_metrics


ECE_N_BINS = 15


def scores_by_patient(
    patient_ids: np.ndarray,
    labels: np.ndarray,
    scores: np.ndarray,
) -> tuple[list[str], dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Group hour-level arrays by patient, preserving first-seen order."""
    labels_p: dict[str, list[int]] = {}
    scores_p: dict[str, list[float]] = {}
    ordered: list[str] = []
    for pid, y, s in zip(patient_ids, labels, scores, strict=False):
        key = str(pid)
        if key not in labels_p:
            labels_p[key] = []
            scores_p[key] = []
            ordered.append(key)
        labels_p[key].append(int(y))
        scores_p[key].append(float(s))
    return (
        ordered,
        {k: np.asarray(v, dtype=int) for k, v in labels_p.items()},
        {k: np.asarray(v, dtype=np.float64) for k, v in scores_p.items()},
    )


def expected_calibration_error(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    *,
    n_bins: int = ECE_N_BINS,
) -> float:
    """Equal-width ECE on a probability scale in ``[0, 1]``."""
    y = np.asarray(y_true, dtype=np.float64).ravel()
    p = np.clip(np.asarray(y_prob, dtype=np.float64).ravel(), 0.0, 1.0)
    if y.size == 0 or y.size != p.size:
        return float("nan")
    edges = np.linspace(0.0, 1.0, int(n_bins) + 1)
    ece = 0.0
    for i in range(int(n_bins)):
        lo, hi = edges[i], edges[i + 1]
        if i == int(n_bins) - 1:
            mask = (p >= lo) & (p <= hi)
        else:
            mask = (p >= lo) & (p < hi)
        if not np.any(mask):
            continue
        ece += float(mask.mean()) * abs(float(y[mask].mean()) - float(p[mask].mean()))
    return float(ece)


def fit_isotonic_probability(
    scores: np.ndarray,
    labels: np.ndarray,
) -> IsotonicRegression:
    """Fit a monotone map from decision scores to ``[0, 1]`` probabilities."""
    x = np.asarray(scores, dtype=np.float64).ravel()
    y = np.asarray(labels, dtype=np.float64).ravel()
    if x.size == 0:
        raise ValueError("empty isotonic calibration set")
    if x.size != y.size:
        raise ValueError("isotonic scores and labels have different lengths")
    model = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
    model.fit(x, y)
    return model


def apply_isotonic_probability(
    model: IsotonicRegression,
    scores: np.ndarray,
) -> np.ndarray:
    """Apply a fitted isotonic map and clip to ``[0, 1]``."""
    x = np.asarray(scores, dtype=np.float64).ravel()
    return np.clip(np.asarray(model.predict(x), dtype=np.float64), 0.0, 1.0)


def compute_calibration_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    *,
    n_bins: int = ECE_N_BINS,
) -> dict[str, float]:
    """Brier and ECE on already-mapped probabilities."""
    y = np.asarray(y_true, dtype=np.float64).ravel()
    p = np.clip(np.asarray(y_prob, dtype=np.float64).ravel(), 0.0, 1.0)
    if y.size == 0 or y.size != p.size:
        return {"brier": float("nan"), "ece": float("nan")}
    return {
        "brier": float(brier_score_loss(y, p)),
        "ece": expected_calibration_error(y, p, n_bins=n_bins),
    }


def calibrate_scores_isotonic(
    scores_fit: np.ndarray,
    labels_fit: np.ndarray,
    scores_eval: np.ndarray,
) -> np.ndarray:
    """Fit isotonic on ``(scores_fit, labels_fit)`` and transform ``scores_eval``."""
    model = fit_isotonic_probability(scores_fit, labels_fit)
    return apply_isotonic_probability(model, scores_eval)


def compute_operating_metrics(
    patient_ids: np.ndarray,
    labels: np.ndarray,
    scores: np.ndarray,
    threshold: float,
    *,
    score_is_probability: bool = False,
) -> dict[str, float]:
    """Utility, ranking, and τ-threshold burden on the decision score."""
    y = np.asarray(labels)
    s = np.asarray(scores, dtype=np.float64)
    pids, labels_p, scores_p = scores_by_patient(patient_ids, y, s)
    official = evaluate_official_metrics(pids, labels_p, scores_p, threshold)
    pred = (s >= float(threshold)).astype(np.int32)
    sens, spec = compute_sens_spec(y, pred)
    tp = int(np.sum((y == 1) & (pred == 1)))
    fp = int(np.sum((y == 0) & (pred == 1)))
    fn = int(np.sum((y == 1) & (pred == 0)))
    nne = number_needed_to_alert(y, pred.astype(bool))
    return {
        "auroc": float(roc_auc_score(y, s)) if len(np.unique(y)) > 1 else float("nan"),
        "auprc": float(average_precision_score(y, s)) if np.asarray(y).sum() > 0 else float("nan"),
        "utility": float(official["utility"]),
        "sensitivity": float(sens),
        "specificity": float(spec),
        "f_measure": float(2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) else 0.0,
        "threshold": float(threshold),
        "nne": float(nne["nne"]),
        "ppv": float(nne["ppv"]),
        "alert_rate": float(pred.mean()) if pred.size else 0.0,
        "fpr": float(1.0 - float(spec)),
        "score_is_probability": float(1.0 if score_is_probability else 0.0),
    }


def compute_reported_metrics(
    patient_ids: np.ndarray,
    labels: np.ndarray,
    scores: np.ndarray,
    threshold: float,
    *,
    scores_fit: np.ndarray | None = None,
    labels_fit: np.ndarray | None = None,
    score_is_probability: bool = False,
    ece_bins: int = ECE_N_BINS,
) -> dict[str, float]:
    """Full result-table bundle: decision-score metrics + isotonic Brier/ECE.

    ``scores`` / ``threshold`` drive Utility, AUROC, AUPRC, NNE, FPR, and
    alert rate. When ``scores_fit`` and ``labels_fit`` are given (hospital-A
    OOF), Brier and ECE use the isotonic image of ``scores``.
    """
    m = compute_operating_metrics(
        patient_ids,
        labels,
        scores,
        threshold,
        score_is_probability=score_is_probability,
    )
    if scores_fit is None or labels_fit is None:
        m["brier"] = float("nan")
        m["ece"] = float("nan")
        m["calibration_scale"] = "none"
        return m
    probs = calibrate_scores_isotonic(scores_fit, labels_fit, scores)
    m.update(compute_calibration_metrics(labels, probs, n_bins=ece_bins))
    m["calibration_scale"] = "isotonic_A_oof"
    return m


def compute_sens_spec(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> tuple[float, float]:
    tp = np.sum((y_true == 1) & (y_pred == 1))
    fn = np.sum((y_true == 1) & (y_pred == 0))
    tn = np.sum((y_true == 0) & (y_pred == 0))
    fp = np.sum((y_true == 0) & (y_pred == 1))
    sens = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    return float(sens), float(spec)


def number_needed_to_alert(
    y_true: np.ndarray,
    alert_mask: np.ndarray,
    *,
    defer_mask: np.ndarray | None = None,
) -> dict[str, float]:
    """Compute the reciprocal of precision among hours with active alerts."""


    y = np.asarray(y_true).astype(np.int32).ravel()
    alert = np.asarray(alert_mask).astype(bool).ravel()
    if y.shape != alert.shape:
        raise ValueError("y_true  and alert_mask must have the same length")
    if defer_mask is not None:
        defer = np.asarray(defer_mask).astype(bool).ravel()
        if defer.shape != alert.shape:
            raise ValueError("defer_mask length does not match")
        alert = alert & ~defer
    n_alert = int(alert.sum())
    n_tp = int(((y == 1) & alert).sum())
    ppv = float(n_tp / n_alert) if n_alert > 0 else 0.0
    if n_tp <= 0:
        nne = float("inf")
    else:
        nne = float(n_alert / n_tp)
    return {
        "nne": nne,
        "ppv": ppv,
        "n_alert": float(n_alert),
        "n_tp_alert": float(n_tp),
    }


def compute_ranking_curves(
    y_true: np.ndarray,
    y_score: np.ndarray,
) -> dict[str, Any]:
    """Hour-level ROC / PR arrays and areas (continuous scores, do not binarize).

    AUROC uses ``roc_auc_score``; AUPRC uses Average Precision
    (``average_precision_score``), matching ``train_b5_lgbm.py``.
    """
    y = np.asarray(y_true).astype(np.int32).ravel()
    s = np.asarray(y_score, dtype=np.float64).ravel()
    if y.shape != s.shape:
        raise ValueError("y_true  and y_score must have the same length")
    if y.size == 0:
        raise ValueError("empty y_true / y_score")
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    prevalence = float(n_pos / y.size)
    fpr, tpr, roc_thresholds = roc_curve(y, s)
    precision, recall, pr_thresholds = precision_recall_curve(y, s)
    auroc = float(roc_auc_score(y, s)) if n_pos > 0 and n_neg > 0 else float("nan")
    auprc = float(average_precision_score(y, s)) if n_pos > 0 else float("nan")
    return {
        "fpr": fpr,
        "tpr": tpr,
        "roc_thresholds": roc_thresholds,
        "precision": precision,
        "recall": recall,
        "pr_thresholds": pr_thresholds,
        "auroc": auroc,
        "auprc": auprc,
        "prevalence": prevalence,
        "n": int(y.size),
        "n_pos": n_pos,
        "n_neg": n_neg,
    }


def operating_point_on_curves(
    y_true: np.ndarray,
    y_score: np.ndarray,
    threshold: float,
) -> dict[str, float]:
    """TPR / FPR / Precision / Recall at a fixed working-point threshold τ."""
    y = np.asarray(y_true).astype(np.int32).ravel()
    s = np.asarray(y_score, dtype=np.float64).ravel()
    pred = (s >= float(threshold)).astype(np.int32)
    sens, spec = compute_sens_spec(y, pred)
    tp = int(((y == 1) & (pred == 1)).sum())
    fp = int(((y == 0) & (pred == 1)).sum())
    ppv = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    return {
        "threshold": float(threshold),
        "tpr": float(sens),
        "fpr": float(1.0 - spec),
        "recall": float(sens),
        "precision": ppv,
        "specificity": float(spec),
    }

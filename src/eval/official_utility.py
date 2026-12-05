from __future__ import annotations

from typing import Sequence
import numpy as np


DT_EARLY = -12


DT_OPTIMAL = -6


DT_LATE = 3


MAX_U_TP = 1.0


MIN_U_FN = -2.0


U_FP = -0.05


U_TN = 0.0


def hourly_prediction_utility(
    labels: np.ndarray,
    predictions: np.ndarray,
    dt_early: int = DT_EARLY,
    dt_optimal: int = DT_OPTIMAL,
    dt_late: float = DT_LATE,
    max_u_tp: float = MAX_U_TP,
    min_u_fn: float = MIN_U_FN,
    u_fp: float = U_FP,
    u_tn: float = U_TN,
) -> np.ndarray:
    """Official per-hour utility vector (same arithmetic as evaluate_sepsis_score.py)."""
    labels = np.asarray(labels)
    predictions = np.asarray(predictions)
    if np.any(labels):
        is_septic = True
        t_sepsis = int(np.argmax(labels) - dt_optimal)
    else:
        is_septic = False
        t_sepsis = float("inf")

    n = len(labels)
    m_1 = float(max_u_tp) / float(dt_optimal - dt_early)
    b_1 = -m_1 * dt_early
    m_2 = float(-max_u_tp) / float(dt_late - dt_optimal)
    b_2 = -m_2 * dt_late
    m_3 = float(min_u_fn) / float(dt_late - dt_optimal)
    b_3 = -m_3 * dt_optimal

    u = np.zeros(n, dtype=np.float64)
    for t in range(n):
        if t <= t_sepsis + dt_late:
            if is_septic and predictions[t]:
                if t <= t_sepsis + dt_optimal:
                    u[t] = max(m_1 * (t - t_sepsis) + b_1, u_fp)
                elif t <= t_sepsis + dt_late:
                    u[t] = m_2 * (t - t_sepsis) + b_2
            elif not is_septic and predictions[t]:
                u[t] = u_fp
            elif is_septic and not predictions[t]:
                if t <= t_sepsis + dt_optimal:
                    u[t] = 0
                elif t <= t_sepsis + dt_late:
                    u[t] = m_3 * (t - t_sepsis) + b_3
            elif not is_septic and not predictions[t]:
                u[t] = u_tn
    return u


def compute_prediction_utility(
    labels: np.ndarray,
    predictions: np.ndarray,
    dt_early: int = DT_EARLY,
    dt_optimal: int = DT_OPTIMAL,
    dt_late: float = DT_LATE,
    max_u_tp: float = MAX_U_TP,
    min_u_fn: float = MIN_U_FN,
    u_fp: float = U_FP,
    u_tn: float = U_TN,
) -> float:
    """Official per-patient utility (same logic as evaluate_sepsis_score.py)."""
    return float(
        np.sum(
            hourly_prediction_utility(
                labels,
                predictions,
                dt_early=dt_early,
                dt_optimal=dt_optimal,
                dt_late=dt_late,
                max_u_tp=max_u_tp,
                min_u_fn=min_u_fn,
                u_fp=u_fp,
                u_tn=u_tn,
            )
        )
    )


def delta_u_from_labels(labels: np.ndarray) -> np.ndarray:
    """Per-hour ΔU = U(pred=1) − U(pred=0) from official scoring.

    This is the champion LightGBM regression target. Hours before the
    SepsisLabel turn-on can still have positive ΔU (early warning window).
    """
    labels = np.asarray(labels)
    n = labels.shape[0]
    ones = np.ones(n, dtype=np.int32)
    zeros = np.zeros(n, dtype=np.int32)
    return hourly_prediction_utility(labels, ones) - hourly_prediction_utility(labels, zeros)


def normalized_utility_from_records(
    patient_ids: Sequence[str],
    labels_per_patient: dict[str, np.ndarray],
    predictions_per_patient: dict[str, np.ndarray],
) -> float:
    """Compute official normalized utility for a cohort.

    patient_ids must be in the same order; labels and predictions per patient
    must be full hourly sequences (0/1).
    """
    observed = []
    best = []
    inaction = []
    for pid in patient_ids:
        labels = labels_per_patient[pid]
        preds = predictions_per_patient[pid]
        n = len(labels)
        observed.append(compute_prediction_utility(labels, preds))
        inaction.append(compute_prediction_utility(labels, np.zeros(n, dtype=int)))
        if np.any(labels):
            t_sepsis = int(np.argmax(labels) - DT_OPTIMAL)
            best_pred = np.zeros(n, dtype=int)
            start = max(0, t_sepsis + DT_EARLY)
            end = min(t_sepsis + DT_LATE + 1, n)
            best_pred[start:end] = 1
            best.append(compute_prediction_utility(labels, best_pred))
        else:
            best.append(0.0)

    total_obs = float(sum(observed))
    total_best = float(sum(best))
    total_inaction = float(sum(inaction))
    if abs(total_best - total_inaction) < 1e-12:
        return 0.0
    return (total_obs - total_inaction) / (total_best - total_inaction)


def evaluate_official_metrics(
    patient_ids: Sequence[str],
    labels_per_patient: dict[str, np.ndarray],
    probabilities_per_patient: dict[str, np.ndarray],
    threshold: float,
) -> dict[str, float]:
    """Return official-style AUROC, AUPRC, Accuracy, F-measure, Utility.

    Probabilities are thresholded to produce binary predictions.
    """
    # Recompute AUROC/AUPRC using official-style concatenation.
    labels = np.concatenate([labels_per_patient[pid] for pid in patient_ids])
    probs = np.concatenate([probabilities_per_patient[pid] for pid in patient_ids])
    preds = (probs >= threshold).astype(int)

    from sklearn.metrics import average_precision_score, roc_auc_score

    auroc = roc_auc_score(labels, probs)
    auprc = average_precision_score(labels, probs)

    # Accuracy and F-measure (official definitions).
    tp = np.sum((labels == 1) & (preds == 1))
    fp = np.sum((labels == 0) & (preds == 1))
    fn = np.sum((labels == 1) & (preds == 0))
    tn = np.sum((labels == 0) & (preds == 0))
    total = tp + fp + fn + tn
    accuracy = float((tp + tn) / total) if total > 0 else 1.0
    f_measure = float(2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) > 0 else 1.0

    predictions_per_patient = {pid: (probs >= threshold).astype(int) for pid, probs in probabilities_per_patient.items()}
    utility = normalized_utility_from_records(patient_ids, labels_per_patient, predictions_per_patient)

    return {
        "auroc": float(auroc),
        "auprc": float(auprc),
        "accuracy": accuracy,
        "f_measure": f_measure,
        "utility": utility,
    }

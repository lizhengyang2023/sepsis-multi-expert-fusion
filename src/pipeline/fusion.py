"""Fit and evaluate the three fusion policies on the paper's expert pools."""

from itertools import combinations

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import roc_auc_score

from eval.metrics import compute_reported_metrics
from models.lightgbm import exact_utility_threshold
from pipeline.benchmark_train import _route_scores_r1, _route_scores_r2
from router.strategies import RouterThresholds, _fit_logistic_coef

SIGNATURE = "champion"
NATIVE = "tree"
COMPLETION = "comp_obs"
POOLS = ((SIGNATURE, NATIVE), (SIGNATURE, COMPLETION), (SIGNATURE, NATIVE, COMPLETION))
LABELS = {SIGNATURE: "S", NATIVE: "N", COMPLETION: "C"}


class Calibrators:
    def __init__(self, scores, labels):
        self.models = {
            name: IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip").fit(values, labels)
            for name, values in scores.items()
        }
        self.cache = {}

    def is_fitted(self, name):
        return name in self.models

    def values(self, name, scores):
        return self.models[name].predict(scores)

    def transform_raw(self, name, score):
        return self.cache[name][score]

    def bind(self, scores):
        self.cache = {}
        for name, values in scores.items():
            unique = np.unique(values)
            self.cache[name] = dict(zip(unique, self.values(name, unique)))


def uncertainty(meta, expert):
    return np.clip(0.5 * meta["q_missing"] + 0.5 * (1 - meta["coverage"][expert]), 0, 1)


def samples(meta, scores):
    rows = []
    uncertainties = {name: uncertainty(meta, name) for name in scores}
    for i in range(len(meta["labels"])):
        rows.append({
            "raw_scores": {name: float(values[i]) for name, values in scores.items()},
            "uncertainties": {name: float(values[i]) for name, values in uncertainties.items()},
            "q_missing": float(meta["q_missing"][i]),
            "q_stale": float(meta["q_stale"][i]),
            "q_complete": float(meta["q_complete"][i]),
            "hour_t": int(meta["hour_t"][i]),
            "never_observed_rate": float(meta["never_observed_rate"][i]),
        })
    return rows


def design(meta, scores, pool, bank):
    probabilities = [bank.values(name, scores[name]) for name in pool]
    disagreement = np.max(probabilities, axis=0) - np.min(probabilities, axis=0)
    return np.column_stack([
        *probabilities, *(uncertainty(meta, name) for name in pool),
        meta["q_missing"], meta["q_stale"], meta["q_complete"],
        meta["hour_t"] / 48.0, disagreement, np.ones(len(disagreement)),
    ])


def logistic_scores(matrix, coef):
    return 1.0 / (1.0 + np.exp(-np.clip(matrix @ coef, -30, 30)))


def stack(a, b, a_scores, b_scores, pool, bank):
    x_a = design(a, a_scores, pool, bank)
    x_b = design(b, b_scores, pool, bank)
    trials = []
    for c in (0.01, 0.1, 1.0, 10.0, 100.0):
        coef = _fit_logistic_coef(x_a, a["labels"], C=c)
        scored = logistic_scores(x_a, coef)
        _, proxy = exact_utility_threshold(scored, a["delta_u"], lower=0, upper=1)
        auc = roc_auc_score(a["labels"], scored)
        trials.append((proxy, auc, c, coef, scored))
    best = trials[0]
    for item in trials[1:]:
        proxy, auc, c = item[:3]
        best_proxy, best_auc, best_c = best[:3]
        if proxy > best_proxy + 1e-12 or (
            abs(proxy - best_proxy) <= 1e-12
            and (auc > best_auc + 1e-12 or (abs(auc - best_auc) <= 1e-12 and c < best_c))
        ):
            best = item
    return best[4], logistic_scores(x_b, best[3]), best[2]


def evaluate(a, b, a_scores, b_scores):
    def metrics(train, test, fused=False):
        limits = (0, 1) if fused else (-0.2, 0.2)
        tau, _ = exact_utility_threshold(train, a["delta_u"], lower=limits[0], upper=limits[1])
        return compute_reported_metrics(
            b["patient_id"], b["labels"], test, tau, scores_fit=train,
            labels_fit=a["labels"], score_is_probability=fused,
        )

    experts = {f"B_expert_{name}": metrics(a_scores[name], b_scores[name]) for name in a_scores}
    baseline = experts[f"B_expert_{SIGNATURE}"]
    cells = []
    curves = {}

    def add(scheme, pool, report, activation, scores):
        report["delta_utility_vs_S"] = report["utility"] - baseline["utility"]
        cells.append({"scheme": scheme, "pool": "+".join(LABELS[e] for e in pool),
                      "router": scheme.split(" / ")[-1], "experts": list(pool),
                      "metrics": report, "activation": activation, "tau": report["threshold"]})
        curves[scheme] = {"scores": scores, "tau": report["threshold"]}

    hours = len(b["labels"])
    add("S", (SIGNATURE,), baseline.copy(), {
        "n_hours": hours, "mean_n_active": 1.0, "primary_only_rate": 1.0,
        "rate_by_expert": {SIGNATURE: 1.0},
    }, b_scores[SIGNATURE])
    bank = Calibrators(a_scores, a["labels"])
    a_rows, b_rows = samples(a, a_scores), samples(b, b_scores)
    thresholds = RouterThresholds()
    both = {name: np.concatenate([a_scores[name], b_scores[name]]) for name in a_scores}
    bank.bind(both)
    for pool in POOLS:
        label = "+".join(LABELS[name] for name in pool)
        for policy, route in (("R1-S", _route_scores_r1), ("R2-S", _route_scores_r2)):
            train, _ = route(a_rows, bank, thresholds, pool, primary=SIGNATURE)
            test, activation = route(b_rows, bank, thresholds, pool, primary=SIGNATURE)
            add(f"{label} / {policy}", pool, metrics(train, test, fused=True), activation, test)
        train, test, c = stack(a, b, a_scores, b_scores, pool, bank)
        add(f"{label} / R3-S", pool, metrics(train, test, fused=True), {
            "n_hours": hours, "mean_n_active": float(len(pool)), "primary_only_rate": 0.0,
            "rate_by_expert": dict.fromkeys(pool, 1.0),
        }, test)
        cells[-1]["regularization_C"] = c
    return {"baseline_utility_S": baseline["utility"], "cells": cells}, experts, curves


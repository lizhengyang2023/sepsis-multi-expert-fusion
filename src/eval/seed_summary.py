"""Aggregate S-primary matrix results across A-fold seeds.

Raw per-seed values are stored at full precision. Paper tables display
four-decimal mean ± sample standard deviation so that near-zero SDs are
not collapsed to ``0.000`` at three decimals.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

PAPER_METRIC_KEYS: tuple[str, ...] = ("utility", "delta_utility_vs_S", "auroc", "auprc")
PAPER_HEADER = ("Utility", r"$\Delta U_S$", "AUROC", "AUPRC")
DEFAULT_SEEDS: tuple[int, ...] = (3, 11, 17)
PAPER_DISPLAY_DECIMALS = 4


def format_mean_pm_std(values: np.ndarray, *, decimals: int = PAPER_DISPLAY_DECIMALS) -> str:
    """Mean ± sample SD at the paper display precision."""
    x = np.asarray(values, dtype=np.float64).ravel()
    x = x[np.isfinite(x)]
    if x.size == 0:
        return "—"
    mean = float(np.mean(x))
    std = float(np.std(x, ddof=1)) if x.size > 1 else 0.0
    return f"{mean:.{decimals}f} ± {std:.{decimals}f}"


def _cell_by_scheme(matrix: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {str(c["scheme"]): c for c in matrix.get("cells") or []}


def load_seed_matrix(seed_dir: Path) -> dict[str, Any]:
    for rel in (
        "s_primary_eval_matrix.json",
        "pipeline/s_primary_eval_matrix.json",
    ):
        path = seed_dir / rel
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))
    raise FileNotFoundError(f"no s_primary_eval_matrix.json under {seed_dir}")


def load_seed_results(seed_dir: Path) -> dict[str, Any]:
    for rel in ("results.json", "pipeline/results.json"):
        path = seed_dir / rel
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))
    return {}


def aggregate_matrices(
    seed_matrices: dict[int, dict[str, Any]],
) -> dict[str, Any]:
    seeds = sorted(seed_matrices)
    schemes = [c["scheme"] for c in next(iter(seed_matrices.values()))["cells"]]
    cells: list[dict[str, Any]] = []
    for scheme in schemes:
        raw: dict[str, dict[int, float]] = {k: {} for k in PAPER_METRIC_KEYS}
        for seed in seeds:
            metrics = _cell_by_scheme(seed_matrices[seed])[scheme]["metrics"]
            for key in PAPER_METRIC_KEYS:
                raw[key][seed] = float(metrics[key])
        display = {
            key: format_mean_pm_std(np.array([raw[key][s] for s in seeds]))
            for key in PAPER_METRIC_KEYS
        }
        if scheme == "S":
            display["delta_utility_vs_S"] = "—"
        cells.append(
            {
                "scheme": scheme,
                "raw": raw,
                "display": display,
            }
        )
    return {
        "seeds": seeds,
        "n_seeds": len(seeds),
        "paper_metrics": list(PAPER_METRIC_KEYS),
        "dispersion": "sample_standard_deviation",
        "display_decimals": PAPER_DISPLAY_DECIMALS,
        "cells": cells,
    }


def aggregate_single_experts(
    seed_results: dict[int, dict[str, Any]],
) -> dict[str, Any]:
    """Table 1 experts from each seed's results.json B_* blocks."""
    mapping = (
        ("N", "B_expert_tree", "B_tree"),
        ("S", "B_expert_champion", "B_r0"),
        ("C", "B_expert_comp_obs"),
    )
    seeds = sorted(seed_results)
    rows: list[dict[str, Any]] = []
    for label, *keys in mapping:
        raw: dict[str, dict[int, float]] = {k: {} for k in ("utility", "auroc", "auprc")}
        for seed in seeds:
            block = {}
            for key in keys:
                block = seed_results[seed].get(key) or {}
                if block:
                    break
            for metric in raw:
                raw[metric][seed] = float(block[metric])
        rows.append(
            {
                "expert": label,
                "raw": raw,
                "display": {
                    metric: format_mean_pm_std(np.array([raw[metric][s] for s in seeds]))
                    for metric in raw
                },
            }
        )
    return {"seeds": seeds, "rows": rows}


def paper_matrix_markdown(aggregate: dict[str, Any]) -> str:
    lines = [
        "| Scheme | Utility | $\\Delta U_S$ | AUROC | AUPRC |",
        "|---|---:|---:|---:|---:|",
    ]
    for cell in aggregate["cells"]:
        d = cell["display"]
        lines.append(
            f"| {cell['scheme']} | {d['utility']} | {d['delta_utility_vs_S']} | "
            f"{d['auroc']} | {d['auprc']} |"
        )
    return "\n".join(lines)


def paper_expert_markdown(aggregate: dict[str, Any]) -> str:
    name = {"N": r"Native feature tree ($N$)", "S": r"Signature feature tree ($S$) [6]", "C": r"Completion-augmented tree ($C$)"}
    lines = [
        "| Expert | Utility | AUROC | AUPRC |",
        "|---|---:|---:|---:|",
    ]
    for row in aggregate["rows"]:
        d = row["display"]
        lines.append(
            f"| {name.get(row['expert'], row['expert'])} | {d['utility']} | "
            f"{d['auroc']} | {d['auprc']} |"
        )
    return "\n".join(lines)


def write_seed_aggregate(
    *,
    output_dir: Path,
    seed_dirs: dict[int, Path],
) -> dict[str, Any]:
    matrices = {seed: load_seed_matrix(path) for seed, path in seed_dirs.items()}
    results = {}
    for seed, path in seed_dirs.items():
        try:
            results[seed] = load_seed_results(path)
        except FileNotFoundError:
            results[seed] = {}
    payload = {
        "matrix": aggregate_matrices(matrices),
        "experts": aggregate_single_experts(results) if all(results.values()) else None,
        "seed_dirs": {str(k): str(v) for k, v in seed_dirs.items()},
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "seed_aggregate.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )
    md = [
        "# Multi-seed S-primary summary",
        "",
        f"- seeds: {payload['matrix']['seeds']}",
        f"- paper display: mean ± sample SD, {PAPER_DISPLAY_DECIMALS} decimals",
        "- raw per-seed values are in `seed_aggregate.json` (unrounded)",
        "",
        "## Table 2 (paper columns)",
        "",
        paper_matrix_markdown(payload["matrix"]),
        "",
    ]
    if payload["experts"] is not None:
        md.extend(["## Table 1 (paper columns)", "", paper_expert_markdown(payload["experts"]), ""])
    (output_dir / "seed_aggregate.md").write_text("\n".join(md), encoding="utf-8")
    return payload

"""Export the hospital-B records used by the manuscript tables.

Reads the three seed directories from a completed run and writes
machine-readable tables plus a LaTeX fragment for the supplementary file.

Usage
-----
  python src/export_supplementary_results.py paper
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

SEEDS = (3, 11, 17)
EXPERT_KEYS = (
    ("N", "B_expert_tree", "Native feature tree ($N$)"),
    ("S", "B_expert_champion", "Signature feature tree ($S$)"),
    ("C", "B_expert_comp_obs", "Completion-augmented tree ($C$)"),
)
METRIC_FIELDS = (
    "utility",
    "delta_utility_vs_S",
    "auroc",
    "auprc",
    "sensitivity",
    "specificity",
    "f_measure",
    "ppv",
    "nne",
    "alert_rate",
    "fpr",
    "brier",
    "ece",
    "threshold",
)
ACTIVATION_FIELDS = (
    ("mean_n_active", "mean_n_active"),
    ("primary_only_rate", "s_only_rate"),
    ("a_S", "a_S"),
    ("a_N", "a_N"),
    ("a_C", "a_C"),
)


def paper_scheme(raw: str) -> str:
    return raw.replace(" / ", "/").replace("-S", "")


def latex_scheme(scheme: str) -> str:
    if scheme == "S":
        return r"$S$"
    pool, router = scheme.split("/")
    pool = pool.replace("+", "{+}")
    return f"${pool}$/{router}"


def mean_sd(values: list[float]) -> tuple[float, float]:
    x = np.asarray(values, dtype=np.float64)
    return float(np.mean(x)), float(np.std(x, ddof=1))


def display(mean: float, sd: float) -> str:
    return f"${mean:.4f}\\pm{sd:.4f}$"


def load_seed(root: Path, seed: int) -> tuple[dict, dict]:
    seed_dir = root / f"seed{seed}"
    matrix = json.loads((seed_dir / "s_primary_eval_matrix.json").read_text(encoding="utf-8"))
    results = json.loads((seed_dir / "results.json").read_text(encoding="utf-8"))
    return matrix, results


def cell_record(seed: int, cell: dict) -> dict:
    metrics = cell["metrics"]
    activation = cell.get("activation") or {}
    rates = activation.get("rate_by_expert") or {}
    row = {
        "seed": seed,
        "scheme": paper_scheme(str(cell["scheme"])),
        "pool": cell.get("pool"),
        "router": cell.get("router"),
        "n_hours": activation.get("n_hours"),
    }
    for key in METRIC_FIELDS:
        row[key] = float(metrics[key])
    row["mean_n_active"] = float(activation.get("mean_n_active", float("nan")))
    row["s_only_rate"] = float(activation.get("primary_only_rate", float("nan")))
    row["a_S"] = float(rates.get("champion", 0.0))
    row["a_N"] = float(rates.get("tree", 0.0))
    row["a_C"] = float(rates.get("comp_obs", 0.0))
    return row


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows: list[dict], keys: tuple[str, ...]) -> list[dict]:
    schemes = []
    for row in rows:
        if row["scheme"] not in schemes:
            schemes.append(row["scheme"])
    summary = []
    for scheme in schemes:
        group = [row for row in rows if row["scheme"] == scheme]
        item = {"scheme": scheme, "n_seeds": len(group)}
        for key in keys:
            mean, sd = mean_sd([float(row[key]) for row in group])
            item[f"{key}_mean"] = mean
            item[f"{key}_sd"] = sd
            item[f"{key}_display"] = f"{mean:.4f} ± {sd:.4f}"
        summary.append(item)
    return summary


def latex_table(
    *,
    caption: str,
    label: str,
    headers: list[str],
    rows: list[list[str]],
    spec: str,
) -> str:
    body = "\n".join(r" & ".join(row) + r" \\" for row in rows)
    header = " & ".join(headers) + r" \\"
    return (
        "\\begin{table}[H]\n"
        f"\\caption{{{caption}\\label{{{label}}}}}\n"
        "\\begin{adjustwidth}{-\\extralength}{0cm}\n"
        "\\centering\n"
        "\\small\n"
        "\\setlength{\\tabcolsep}{4pt}\n"
        "\\renewcommand{\\arraystretch}{1.15}\n"
        f"\\begin{{tabular}}{{{spec}}}\n"
        "\\toprule\n"
        f"{header}\n"
        "\\midrule\n"
        f"{body}\n"
        "\\bottomrule\n"
        "\\end{tabular}\n"
        "\\end{adjustwidth}\n"
        "\\end{table}\n"
    )


def expert_rows(root: Path) -> list[dict]:
    rows = []
    for seed in SEEDS:
        _, results = load_seed(root, seed)
        for label, key, _title in EXPERT_KEYS:
            block = results[key]
            rows.append(
                {
                    "seed": seed,
                    "expert": label,
                    "utility": float(block["utility"]),
                    "auroc": float(block["auroc"]),
                    "auprc": float(block["auprc"]),
                }
            )
    return rows


def build_tables(matrix_summary: list[dict], expert_summary: list[dict]) -> str:
    def cell(item: dict, key: str) -> str:
        return display(item[f"{key}_mean"], item[f"{key}_sd"])

    expert_lookup = {row["expert"]: row for row in expert_summary}
    expert_body = []
    for label, _key, title in EXPERT_KEYS:
        row = expert_lookup[label]
        expert_body.append(
            [title, cell(row, "utility"), cell(row, "auroc"), cell(row, "auprc")]
        )
    blocks = [
        latex_table(
            caption=(
                "Individual-expert performance on hospital B. "
                "Values are the mean $\\pm$ sample standard deviation over hospital-A fold seeds 3, 11, and 17."
            ),
            label="tab:s-experts",
            headers=[r"\textbf{Expert}", r"\textbf{Utility}", r"\textbf{AUROC}", r"\textbf{AUPRC}"],
            rows=expert_body,
            spec="@{}lccc@{}",
        )
    ]
    groups = (
        (
            "tab:s-primary",
            "Primary metrics on hospital B for every pool--router configuration.",
            ("utility", "delta_utility_vs_S", "auroc", "auprc"),
            [r"\textbf{Scheme}", "Utility", r"$\Delta U_S$", "AUROC", "AUPRC"],
            "@{}lcccc@{}",
        ),
        (
            "tab:s-operating",
            "Operating-point classification performance at the frozen hospital-A threshold.",
            ("sensitivity", "specificity", "f_measure", "ppv"),
            [r"\textbf{Scheme}", "Sensitivity", "Specificity", "$F_1$", "PPV"],
            "@{}lcccc@{}",
        ),
        (
            "tab:s-burden",
            "Alert burden and the mean number of policy-active experts.",
            ("nne", "alert_rate", "fpr", "mean_n_active"),
            [r"\textbf{Scheme}", "NNE", "Alert rate", "FPR", "Mean active"],
            "@{}lcccc@{}",
        ),
        (
            "tab:s-calibration",
            "Probability calibration after the arm-specific isotonic map fitted on hospital-A out-of-fold scores.",
            ("brier", "ece"),
            [r"\textbf{Scheme}", "Brier", "ECE"],
            "@{}lcc@{}",
        ),
        (
            "tab:s-routing",
            "Frozen alert threshold and policy activation rates.",
            ("threshold", "a_S", "a_N", "a_C"),
            [r"\textbf{Scheme}", r"$\tau$", r"$a_S$", r"$a_N$", r"$a_C$"],
            "@{}lcccc@{}",
        ),
    )
    for label, caption, keys, headers, spec in groups:
        body = []
        for item in matrix_summary:
            body.append([latex_scheme(item["scheme"]), *[cell(item, key) for key in keys]])
        blocks.append(
            latex_table(
                caption=caption + " Values are mean $\\pm$ sample standard deviation.",
                label=label,
                headers=headers,
                rows=body,
                spec=spec,
            )
        )
    return "\n".join(blocks)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_name", help="Name of a completed three-seed run under runs/")
    args = parser.parse_args()
    if Path(args.run_name).name != args.run_name or args.run_name in {".", "..", ""}:
        parser.error("Give a run name, not a path.")
    root = Path(__file__).resolve().parents[1] / "runs" / args.run_name
    out_dir = root / "supplementary"
    records = []
    for seed in SEEDS:
        matrix, _results = load_seed(root, seed)
        for cell in matrix["cells"]:
            records.append(cell_record(seed, cell))
    experts = expert_rows(root)
    summary_keys = METRIC_FIELDS + ("mean_n_active", "s_only_rate", "a_S", "a_N", "a_C")
    matrix_summary = summarize(records, summary_keys)
    expert_summary = []
    for label, _key, _title in EXPERT_KEYS:
        group = [row for row in experts if row["expert"] == label]
        item = {"expert": label, "n_seeds": len(group)}
        for key in ("utility", "auroc", "auprc"):
            mean, sd = mean_sd([float(row[key]) for row in group])
            item[f"{key}_mean"] = mean
            item[f"{key}_sd"] = sd
            item[f"{key}_display"] = f"{mean:.4f} ± {sd:.4f}"
        expert_summary.append(item)

    write_csv(out_dir / "per_seed_hospital_b.csv", records)
    write_csv(out_dir / "summary_hospital_b.csv", matrix_summary)
    write_csv(out_dir / "per_seed_individual_experts.csv", experts)
    write_csv(out_dir / "summary_individual_experts.csv", expert_summary)
    (out_dir / "generated_tables.tex").write_text(
        build_tables(matrix_summary, expert_summary),
        encoding="utf-8",
    )
    manifest = {
        "seeds": list(SEEDS),
        "illustrative_figure_seed": 3,
        "dispersion": "sample_standard_deviation",
        "display_decimals": 4,
        "cohort": "hospital B",
        "files": [
            "per_seed_hospital_b.csv",
            "summary_hospital_b.csv",
            "per_seed_individual_experts.csv",
            "summary_individual_experts.csv",
            "generated_tables.tex",
        ],
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps({"output": str(out_dir), "schemes": len(matrix_summary)}, indent=2))


if __name__ == "__main__":
    main()

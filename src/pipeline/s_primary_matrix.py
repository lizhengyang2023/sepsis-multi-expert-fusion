from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence
import numpy as np
from eval.metrics import compute_ranking_curves, operating_point_on_curves


def _apply_paper_plot_style() -> None:
    import matplotlib as mpl

    mpl.rcParams.update(
        {
            "font.family": "Times New Roman",
            "mathtext.fontset": "stix",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def _paper_scheme_label(name: str) -> str:
    """Normalize internal matrix scheme labels (e.g. 'S+N / R1-S') to paper notation ('S+N/R1')."""
    text = str(name).strip()
    text = text.replace(" / ", "/")
    for suffix in ("-S",):
        if text.endswith(suffix):
            text = text[: -len(suffix)]
    return text


def _plot_curves(
    curve_payload: dict[str, dict[str, Any]],
    labels: np.ndarray,
    out_dir: Path,
) -> dict[str, str]:
    import matplotlib.pyplot as plt

    _apply_paper_plot_style()
    colors = [
        "#D7191C",
        "#2C7BB6",
        "#1B9E77",
        "#E66101",
        "#7570B3",
        "#4D4D4D",
        "#CA0020",
        "#0571B0",
        "#008837",
        "#7B3294",
    ]
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    title_fs = 12.0
    label_fs = 11.2
    tick_fs = 10.2
    legend_fs = 10.0

    # ROC
    fig_roc, ax_roc = plt.subplots(figsize=(6.8, 5.4))
    ax_roc.plot([0, 1], [0, 1], "--", color="#999999", linewidth=1.1, label="chance")
    for i, (name, payload) in enumerate(curve_payload.items()):
        curves = compute_ranking_curves(labels, payload["scores"])
        c = colors[i % len(colors)]
        disp = _paper_scheme_label(name)
        ax_roc.plot(
            curves["fpr"],
            curves["tpr"],
            color=c,
            linewidth=1.7,
            label=f"{disp} ({curves['auroc']:.5f})",
        )
        op = operating_point_on_curves(labels, payload["scores"], payload["tau"])
        ax_roc.scatter([op["fpr"]], [op["tpr"]], color=c, s=28, zorder=3)
    ax_roc.set_xlabel("False Positive Rate", fontsize=label_fs, labelpad=6)
    ax_roc.set_ylabel("True Positive Rate", fontsize=label_fs, labelpad=6)
    ax_roc.tick_params(axis="both", labelsize=tick_fs)
    ax_roc.set_xlim(0, 1)
    ax_roc.set_ylim(0, 1)
    ax_roc.set_title("ROC on hospital B", fontsize=title_fs, pad=10)
    ax_roc.legend(
        loc="lower right",
        fontsize=legend_fs,
        frameon=True,
        facecolor="white",
        edgecolor="#DDDDDD",
        framealpha=0.92,
        labelspacing=0.32,
        borderpad=0.45,
    )
    ax_roc.spines["top"].set_visible(False)
    ax_roc.spines["right"].set_visible(False)
    roc_path = fig_dir / "s_primary_roc.png"
    fig_roc.tight_layout()
    fig_roc.savefig(roc_path, dpi=1200, bbox_inches="tight", pad_inches=0.05)
    fig_roc.savefig(fig_dir / "s_primary_roc.pdf", bbox_inches="tight", pad_inches=0.05)
    plt.close(fig_roc)

    # PRC
    fig_pr, ax_pr = plt.subplots(figsize=(6.8, 5.4))
    prevalence = float(np.asarray(labels).mean())
    ax_pr.axhline(
        prevalence,
        linestyle="--",
        color="#999999",
        linewidth=1.1,
        label=f"base {prevalence:.5f}",
    )
    for i, (name, payload) in enumerate(curve_payload.items()):
        curves = compute_ranking_curves(labels, payload["scores"])
        c = colors[i % len(colors)]
        disp = _paper_scheme_label(name)
        ax_pr.plot(
            curves["recall"],
            curves["precision"],
            color=c,
            linewidth=1.7,
            label=f"{disp} ({curves['auprc']:.5f})",
        )
        op = operating_point_on_curves(labels, payload["scores"], payload["tau"])
        ax_pr.scatter([op["recall"]], [op["precision"]], color=c, s=28, zorder=3)
    ax_pr.set_xlabel("Recall", fontsize=label_fs, labelpad=6)
    ax_pr.set_ylabel("Precision", fontsize=label_fs, labelpad=6)
    ax_pr.tick_params(axis="both", labelsize=tick_fs)
    ax_pr.set_xlim(0, 1)
    ax_pr.set_ylim(0, 1)
    ax_pr.set_title("PRC on hospital B", fontsize=title_fs, pad=10)
    ax_pr.legend(
        loc="upper right",
        fontsize=legend_fs,
        frameon=True,
        facecolor="white",
        edgecolor="#DDDDDD",
        framealpha=0.92,
        labelspacing=0.32,
        borderpad=0.45,
    )
    ax_pr.spines["top"].set_visible(False)
    ax_pr.spines["right"].set_visible(False)
    pr_path = fig_dir / "s_primary_prc.png"
    fig_pr.tight_layout()
    fig_pr.savefig(pr_path, dpi=1200, bbox_inches="tight", pad_inches=0.05)
    fig_pr.savefig(fig_dir / "s_primary_prc.pdf", bbox_inches="tight", pad_inches=0.05)
    plt.close(fig_pr)

    return {
        "roc": str(roc_path.as_posix()),
        "prc": str(pr_path.as_posix()),
    }


def _plot_utility_bars(cells: Sequence[dict[str, Any]], out_dir: Path) -> str:
    import matplotlib.pyplot as plt

    _apply_paper_plot_style()
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    names = [_paper_scheme_label(c["scheme"]) for c in cells]
    deltas = [float(c["metrics"]["delta_utility_vs_S"]) for c in cells]
    colors = ["#4D4D4D" if d == 0 else ("#1B9E77" if d > 0 else "#D7191C") for d in deltas]
    fig, ax = plt.subplots(figsize=(8.8, 4.7))
    x = np.arange(len(names))
    bars = ax.bar(x, deltas, color=colors, width=0.66, edgecolor="white", linewidth=0.5)
    ax.bar_label(
        bars,
        labels=[f"{d:+.5f}" for d in deltas],
        padding=4,
        fontsize=12.0,
    )
    ax.axhline(0.0, color="#666666", linewidth=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=32, ha="right", rotation_mode="anchor", fontsize=12.5)
    ax.tick_params(axis="y", labelsize=12.5)
    ax.set_ylabel(r"$\Delta$ Normalized Utility vs S", fontsize=13.5, labelpad=6)
    ax.set_title("Utility improvement over S (hospital B)", fontsize=14.0, pad=10)
    lo = min(0.0, min(deltas))
    hi = max(0.0, max(deltas))
    span = max(hi - lo, 1e-4)
    ax.set_ylim(lo - 0.22 * span, hi + 0.24 * span)
    ax.set_xlim(-0.65, len(names) - 0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    path = fig_dir / "s_primary_utility_delta.png"
    fig.tight_layout()
    fig.savefig(path, dpi=600, bbox_inches="tight", pad_inches=0.05)
    fig.savefig(fig_dir / "s_primary_utility_delta.pdf", bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    return str(path.as_posix())

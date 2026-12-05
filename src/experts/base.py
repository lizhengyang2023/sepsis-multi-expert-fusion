from __future__ import annotations


def heuristic_uncertainty(q_missing: float, coverage: float) -> float:
    """``u = 0.5 q_missing + 0.5 (1 - coverage)``."""
    u = 0.5 * float(q_missing) + 0.5 * (1.0 - float(coverage))
    return float(min(max(u, 0.0), 1.0))

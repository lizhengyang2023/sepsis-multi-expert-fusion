from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class QualityVector:
    q_complete: float
    q_missing: float
    q_stale: float

    def as_dict(self) -> dict[str, float]:
        return {
            "q_complete": self.q_complete,
            "q_missing": self.q_missing,
            "q_stale": self.q_stale,
        }

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import numpy as np


@dataclass(frozen=True)
class PatientRecord:
    """One ICU stay as channel-A tensors.

    Shapes
    ------
    values / mask / delta_t : (T, 34)
    static                  : (5,)  Age, Gender, Unit1, Unit2, HospAdmTime
    icu_los                 : (T,)
    labels                  : (T,)
    """

    patient_id: str
    set_name: str
    path: Path
    values: np.ndarray
    mask: np.ndarray
    delta_t: np.ndarray
    static: np.ndarray
    icu_los: np.ndarray
    labels: np.ndarray

    @property
    def n_hours(self) -> int:
        return int(self.labels.shape[0])

    @property
    def has_sepsis(self) -> bool:
        return bool(np.any(self.labels > 0))

    @property
    def n_positive_hours(self) -> int:
        return int(np.sum(self.labels > 0))

    @property
    def dynamic_obs_rate(self) -> float:
        """Fraction of (hour, variable) cells that are observed."""
        return float(self.mask.mean())

    def hours_without_dynamic_obs(self) -> int:
        """Hours with no vital/lab observation at all."""
        return int(np.sum(self.mask.sum(axis=1) == 0))

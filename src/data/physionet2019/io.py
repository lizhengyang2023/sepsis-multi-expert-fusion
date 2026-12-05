from __future__ import annotations

from pathlib import Path
import pandas as pd
from data.physionet2019.constants import ALL_COLS
from data.physionet2019.features import dataframe_to_channel_a
from data.physionet2019.records import PatientRecord


def read_psv(path: Path | str) -> pd.DataFrame:
    """Read one patient PSV; validate column schema."""
    path = Path(path)
    df = pd.read_csv(path, sep="|")
    missing = [c for c in ALL_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"{path.name}: missing columns {missing}")
    extra = [c for c in df.columns if c not in ALL_COLS]
    if extra:
        # Allow unexpected trailing cols but keep only official ones.
        df = df[ALL_COLS]
    else:
        df = df[ALL_COLS]
    if df.empty:
        raise ValueError(f"{path.name}: empty table")
    if not df["ICULOS"].is_monotonic_increasing:
        df = df.sort_values("ICULOS").reset_index(drop=True)
    return df


def load_patient(
    path: Path | str,
    set_name: str = "A",
    *,
    missing_sentinel: float = 0.0,
) -> PatientRecord:
    """Load a single patient into a :class:`PatientRecord`."""
    path = Path(path)
    df = read_psv(path)
    arrays = dataframe_to_channel_a(df, missing_sentinel=missing_sentinel)
    return PatientRecord(
        patient_id=path.stem,
        set_name=set_name.upper(),
        path=path,
        **arrays,
    )

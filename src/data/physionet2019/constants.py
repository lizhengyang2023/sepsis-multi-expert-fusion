from __future__ import annotations


VITAL_COLS: list[str] = [
    "HR",
    "O2Sat",
    "Temp",
    "SBP",
    "MAP",
    "DBP",
    "Resp",
    "EtCO2",
]


LAB_COLS: list[str] = [
    "BaseExcess",
    "HCO3",
    "FiO2",
    "pH",
    "PaCO2",
    "SaO2",
    "AST",
    "BUN",
    "Alkalinephos",
    "Calcium",
    "Chloride",
    "Creatinine",
    "Bilirubin_direct",
    "Glucose",
    "Lactate",
    "Magnesium",
    "Phosphate",
    "Potassium",
    "Bilirubin_total",
    "TroponinI",
    "Hct",
    "Hgb",
    "PTT",
    "WBC",
    "Fibrinogen",
    "Platelets",
]


DYNAMIC_COLS: list[str] = VITAL_COLS + LAB_COLS


STATIC_COLS: list[str] = [
    "Age",
    "Gender",
    "Unit1",
    "Unit2",
    "HospAdmTime",
]


TIME_COL = "ICULOS"


LABEL_COL = "SepsisLabel"


FEATURE_COLS: list[str] = DYNAMIC_COLS + STATIC_COLS + [TIME_COL]


ALL_COLS: list[str] = FEATURE_COLS + [LABEL_COL]


MISSING_SENTINEL = 0.0

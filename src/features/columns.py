"""PhysioNet 2019 column order used by the three expert views."""

VITAL_COLS = ["HR", "O2Sat", "Temp", "SBP", "MAP", "DBP", "Resp", "EtCO2"]

LAB_COLS = [
    "BaseExcess", "HCO3", "FiO2", "pH", "PaCO2", "SaO2", "AST", "BUN",
    "Alkalinephos", "Calcium", "Chloride", "Creatinine", "Bilirubin_direct",
    "Glucose", "Lactate", "Magnesium", "Phosphate", "Potassium",
    "Bilirubin_total", "TroponinI", "Hct", "Hgb", "PTT", "WBC", "Fibrinogen",
    "Platelets",
]

DYNAMIC_COLS = VITAL_COLS + LAB_COLS

STATIC_COLS = ["Age", "Gender", "Unit1", "Unit2", "HospAdmTime"]

TIME_COL = "ICULOS"
LABEL_COL = "SepsisLabel"
BASE_COLS = DYNAMIC_COLS + STATIC_COLS + [TIME_COL]
ALL_COLS = BASE_COLS + [LABEL_COL]

# Irregular sampling counters: Temp, EtCO2, then the 26 laboratories. 28 columns.
COUNT_COLS = ["Temp", "EtCO2", *LAB_COLS]

ROLLING_VITALS = ["HR", "O2Sat", "Temp", "SBP", "MAP", "DBP", "Resp"]

# Paper store signature channels (CinC 2019 Table 2). The other 261 columns
# do not depend on this choice.
SIGNATURE_COLUMNS = ["SOFA", "BUN/CR", "MAP"]

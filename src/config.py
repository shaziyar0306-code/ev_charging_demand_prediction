from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW_CSV = ROOT / "data" / "raw" / "ChargingRecords.csv"
CLEAN_CSV = ROOT / "data" / "processed" / "clean.csv"
FEATURES_CSV = ROOT / "data" / "processed" / "features.csv"
MODELS_DIR = ROOT / "models"
FIGURES_DIR = ROOT / "reports" / "figures"
RESULTS_DIR = ROOT / "reports"

RANDOM_STATE = 42
TEST_SIZE = 0.2

# Features used for modelling (built in features.py)
CATEGORICAL = ["Location", "ChargerCompany", "ChargerType"]
NUMERIC = [
    "Hour", "Day", "Month", "DayOfWeek", "IsWeekend", "TimeOfDay_code",
    "UserPastSessions", "UserPastAvgDemand", "ChargerPastSessions",
]
# Duration is only known AFTER a session ends. Keep False if you want to predict
# demand before/at the start of a session; set True to include it as a feature.
USE_DURATION = False
if USE_DURATION:
    NUMERIC.append("Duration")

TARGET_REG = "Demand"
TARGET_CLF = "HighDemand"

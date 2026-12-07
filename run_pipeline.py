import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

import data_cleaning, features, eda, train_regression, train_classification  # noqa: E402
import explain, forecast  # noqa: E402
from config import RAW_CSV  # noqa: E402


def main():
    if not RAW_CSV.exists():
        sys.exit(f"Dataset not found at {RAW_CSV}.\n"
                 "Download ChargingRecords.csv into data/raw/ first.")
    steps = [("Cleaning", data_cleaning.main), ("Feature engineering", features.main),
             ("EDA", eda.main), ("Regression", train_regression.main),
             ("Classification", train_classification.main),
             ("Explainability", explain.main), ("Forecasting", forecast.main)]
    for name, fn in steps:
        print(f"\n===== {name} =====")
        fn()
    print("\nAll done. Launch the dashboard with:\n  streamlit run dashboard/app.py")


if __name__ == "__main__":
    main()
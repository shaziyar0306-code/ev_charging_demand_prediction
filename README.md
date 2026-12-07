# EV Charging Demand Prediction & Usage Pattern Analysis

End-to-end machine learning project: **data cleaning -> EDA -> feature engineering -> regression -> classification -> explainability (SHAP and LIME) -> forecasting -> Streamlit dashboard**.

## What it does
- **Regression:** predicts the `Demand` of a charging session (Linear Regression, Decision Tree, Random Forest, Gradient Boosting, XGBoost, LightGBM; metrics MAE, MSE, RMSE, R2).
- **Classification:** predicts **High Demand** (Demand >= median) vs **Normal Demand** (Logistic Regression, Decision Tree, Random Forest, KNN, SVM, XGBoost, LightGBM; metrics Accuracy, Precision, Recall, F1, ROC-AUC). Class balance is checked, and Random Oversampling, SMOTE and ADASYN are compared.
- **Explainability:** feature importance, SHAP summary plots, LIME explanations.
- **Forecasting:** 30-day forecast of daily total demand (LightGBM with lag features).
- **Dashboard:** KPIs, filters, trends, live predictions, model comparison, explainability, forecast.

## Project structure
```
ev_charging_project/
|-- data/raw/            <- put ChargingRecords.csv here
|-- data/processed/      <- cleaned data and engineered features (auto-created)
|-- src/                 <- all Python code (one file per step)
|-- models/              <- saved best models (.joblib)
|-- reports/             <- result tables (CSV) and figures
|-- dashboard/app.py     <- Streamlit app
|-- notebooks/           <- optional, for your own experiments
|-- run_pipeline.py      <- runs every step in order
`-- requirements.txt
```

## Dataset
ChargingRecords.csv, about 72,000 EV charging sessions (publicly available transaction data supplied with the project).
Download: [Charging Record dataset](https://drive.google.com/file/d/1PMxUeYp1djE5gxiaPpB2ae3meSQGbhwF/view?usp=sharing)
Save it as `data/raw/ChargingRecords.csv` before running the pipeline.

## Setup (VS Code)
1. Install Python 3.10+ and open this folder in VS Code (`File -> Open Folder`).
2. Open the terminal (`Ctrl + `` ` ``) and create a virtual environment:
   ```bash
   python -m venv venv
   venv\Scripts\activate          # Windows
   source venv/bin/activate       # macOS / Linux
   pip install -r requirements.txt
   ```
3. Download **ChargingRecords.csv** (the "Charging Record" link in the project PDF) and place it in `data/raw/`.

## Run
```bash
python run_pipeline.py            # cleans data, trains models, creates reports (a few minutes)
streamlit run dashboard/app.py    # opens the dashboard in your browser
```

You can also run a single step, e.g. `python src/train_regression.py` (run from the project root, after the earlier steps).

## Key design decisions
- **No data leakage:** the High-Demand threshold (median) is computed on the training set only; historical features (`UserPastSessions`, `UserPastAvgDemand`, `ChargerPastSessions`) use only earlier sessions.
- **`Duration` is not used as a feature by default** because it is only known after a session ends. Set `USE_DURATION = True` in `src/config.py` to include it.
- **Class imbalance:** a median split gives ~50/50 classes, so oversampling is expected to change little; the comparison is still reported in `reports/imbalance_results.csv`.
- SVM is trained on a sample of up to 15,000 rows for speed.

## Outputs
| File | Content |
|---|---|
| `reports/regression_results.csv` | regression metrics for all models |
| `reports/classification_results.csv` | classification metrics for all models |
| `reports/imbalance_results.csv` | Random Oversampling / SMOTE / ADASYN comparison |
| `reports/forecast_*.csv` | forecast and backtest |
| `reports/figures/` | EDA charts, SHAP plots, LIME reports |
| `models/` | best regressor and classifier |

## Results (real dataset, 72,108 sessions after cleaning)
| Task | Best model | Key metrics |
|---|---|---|
| Regression (Demand) | LightGBM | R2 0.373, RMSE 10.58, MAE 7.69 |
| Classification (High vs Normal) | Random Forest | AUC 0.815, F1 0.740, Accuracy 0.732 |
| Forecast (daily total, 30-day backtest) | LightGBM with lags | MAE 627, RMSE 908 |

Main drivers of demand (feature importance and SHAP): a user's past average demand, time of day, past usage counts and charger type.
Highest demand per session: accommodation, bus garage and camping locations; busiest hours are 17:00-19:00.
Class balance is 50/50 (median split), so oversampling, SMOTE and ADASYN made no difference.
Full details: `docs/PROJECT_DOCUMENTATION.md`. Presentation: `presentation/`.

## Git
```bash
git init
git add .
git commit -m "EV charging demand prediction project"
```

## 1. Objective
Analyse EV charging-station usage and predict the **Demand** of each charging session from charger type, location, charger company, time of charging and historical usage. Two problems are solved:
1. **Regression:** predict the Demand value of a session.
2. **Classification:** label a session **High Demand** (Demand >= median) or **Normal Demand** (Demand < median).

The results are explained with feature importance, SHAP and LIME, extended with a 30-day demand forecast, and delivered as a Streamlit dashboard.

## 2. Dataset
- **Source:** ChargingRecords.csv (public EV charging transaction data supplied with the project).
- **Size:** 72,856 raw sessions, 13 columns; **72,108** sessions after cleaning.
- **Period:** 366 days of records (about 30 Sep 2021 to 30 Sep 2022).
- **Columns:** UserID, ChargerID, ChargerCompany, Location, ChargerType, StartDay, StartTime, EndDay, EndTime, StartDatetime, EndDatetime, Duration, Demand.
- **Targets:** `Demand` (regression) and `HighDemand` (classification, derived).

## 3. Data cleaning (`src/data_cleaning.py`)
- The raw file had **no missing values**; 748 rows (about 1%) were removed as duplicates or invalid records (non-positive Demand or Duration, unparseable dates).
- Date and time columns were converted to proper datetime types.
- `Location` text was lower-cased and trimmed.
- **Outliers:** Demand and Duration were capped at their 99th percentile (winsorizing) rather than deleted.

## 4. Exploratory data analysis (`src/eda.py`)
Charts are saved in `reports/figures/` (distribution, demand by location / charger type / company / hour, day-of-week x hour heatmap, correlation matrix). Key findings:

| Question | Finding |
|---|---|
| Highest average demand per session by location | Accommodation (29.3), bus garage (28.6), camping (25.6); next are apartment (18.8) and public area (18.0) |
| By charger type | Type 1 averages 19.2 vs 17.1 for type 0 |
| By charger company | Company 1 averages 18.0 vs 16.8 for company 0 |
| Busiest hours (number of sessions) | 17:00-19:00; 18:00 is the peak with 6,435 sessions |
| Highest demand per session by hour | Night hours 22:00-02:00 (up to 27.6 at 23:00), likely long overnight sessions |
| Weekday vs weekend | Almost identical (17.5 vs 17.7 average demand) |
| Daily total demand | Mean 3,454; median 3,520; range 579 to 5,864 |

## 5. Feature engineering (`src/features.py`)
- **Time features:** Hour, Day, Month, DayOfWeek, IsWeekend, TimeOfDay (Morning / Afternoon / Evening / Night).
- **Historical usage features:** `UserPastSessions`, `UserPastAvgDemand`, `ChargerPastSessions`. These use **only earlier sessions** (data sorted by time, values shifted before aggregating), so a session's own Demand never leaks into its features.
- **Encoding:** Location, ChargerCompany and ChargerType are one-hot encoded; linear, KNN and SVM models also use scaled numeric features.
- **`Duration` is excluded** from the model inputs because it is only known after a session ends. It can be re-enabled with `USE_DURATION = True` in `src/config.py`.

## 6. Regression results (`src/train_regression.py`)
80/20 train-test split (random_state = 42).

| Model | MAE | MSE | RMSE | R2 |
|---|---|---|---|---|
| **LightGBM** | **7.69** | **112.01** | **10.58** | **0.373** |
| Random Forest | 7.69 | 112.51 | 10.61 | 0.370 |
| XGBoost | 7.74 | 113.50 | 10.65 | 0.364 |
| Gradient Boosting | 7.92 | 117.31 | 10.83 | 0.343 |
| Decision Tree | 7.99 | 122.52 | 11.07 | 0.314 |
| Linear Regression | 8.28 | 125.28 | 11.19 | 0.298 |

**Interpretation:** LightGBM is best, but the top three differ by less than 0.01 R2. Tree-based models beat Linear Regression by 7-8 R2 points, so demand depends on non-linear interactions between time, usage history and charger details. R2 of about 0.37 is moderate: the models explain roughly 37% of the variation in demand, which is expected because session length is not available at prediction time.

## 7. Classification results (`src/train_classification.py`)
The High-Demand threshold is the **median Demand of the training set**, so the test set is not used to define the classes.

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| **Random Forest** | **0.732** | 0.714 | 0.768 | **0.740** | **0.815** |
| LightGBM | 0.731 | 0.712 | 0.767 | 0.739 | 0.814 |
| XGBoost | 0.730 | 0.711 | 0.766 | 0.738 | 0.812 |
| Decision Tree | 0.717 | 0.702 | 0.744 | 0.723 | 0.792 |
| SVM | 0.716 | 0.697 | 0.758 | 0.726 | 0.790 |
| KNN | 0.704 | 0.692 | 0.726 | 0.708 | 0.778 |
| Logistic Regression | 0.696 | 0.704 | 0.668 | 0.686 | 0.773 |

**Interpretation:** Random Forest is best (AUC 0.815). The top three are practically tied. Recall (76.8%) is higher than precision (71.4%), so the model finds most high-demand sessions at the cost of some false alarms, which suits capacity planning. SVM was trained on a sample of 15,000 rows for speed.

**Class imbalance:** the classes are exactly 50/50 (median split). Random Oversampling, SMOTE and ADASYN were applied to the best model and gave **identical** scores to no resampling, because there is no minority class to rebalance. The check is recorded in `reports/imbalance_results.csv`.

## 8. Explainability (`src/explain.py`)
Feature importance, SHAP summary plots and LIME explanations are saved in `reports/figures/` and shown in the dashboard's Explainability tab.

| Rank | Classification (Random Forest, share) | Regression (LightGBM, split count) |
|---|---|---|
| 1 | UserPastAvgDemand (43.3%) | ChargerPastSessions (1,766) |
| 2 | UserPastSessions (9.5%) | UserPastAvgDemand (1,593) |
| 3 | Hour (9.4%) | UserPastSessions (1,373) |
| 4 | ChargerPastSessions (6.9%) | Hour (1,144) |
| 5 | TimeOfDay_code (6.8%) | Day (737) |

The two importance measures use different scales, so compare rankings, not numbers. Feature importance and SHAP agree that **a user's past behaviour and the time of day** are the main drivers. One difference: LightGBM's split-count importance ranks `ChargerPastSessions` first, but SHAP ranks it 7th. Split counts favour features with many distinct values, so the SHAP ranking is the more reliable one.

**SHAP findings (both models rank the same top 5: UserPastAvgDemand, TimeOfDay_code, Hour, UserPastSessions, ChargerType):**
- High `UserPastAvgDemand` pushes predictions up; low values push them down.
- Evening and night (higher `TimeOfDay_code` and `Hour`) push predictions up, matching the EDA finding that night sessions draw the most demand.
- Charger type 1 raises predicted demand (matching 19.2 vs 17.1 in the EDA).
- Camping and apartment locations raise predictions; hotel and market locations lower them.
- Users with fewer past sessions tend to have higher predicted demand in the classifier. Treat this with care, because the session counts also grow over time.
- Charger company and the weekend flag contribute little. Note: `UserPastSessions` and `ChargerPastSessions` are running counts that grow over time, so they may partly reflect how far into the dataset a session falls.

## 9. Time-series forecast (`src/forecast.py`)
Daily total demand is forecast with LightGBM using lag features (1, 2, 7, 14 days), a 7-day rolling mean, day of week and month. The last 30 days are held out for a backtest:
- **MAE = 627** (about 18% of the average daily total of 3,454)
- **RMSE = 908** (about 26%)

The model is then refit on all data to forecast the next 30 days (`reports/forecast_future.csv`).

## 10. Streamlit dashboard (`dashboard/app.py`)
Seven tabs with sidebar filters for location, charger type, company and date range:
Overview (KPIs), Demand Analysis, Time Trends, Predict (live regression and classification), Model Comparison, Explainability (importance, SHAP, LIME) and Forecast.

## 11. Business use cases
- **Demand forecasting and capacity planning:** plan chargers and staffing for the 17:00-19:00 peak.
- **Station planning:** accommodation, bus-garage and camping sites show the highest demand per session.
- **Operations:** long night sessions (22:00-02:00) matter for charger availability; schedule maintenance away from peaks.
- **Peak management and customer experience:** use predicted high-demand sessions to reduce waiting at busy times.

## 12. Limitations and next steps
- R2 is moderate (0.37); adding vehicle or battery details, weather or events could help.
- A random split was used; a time-based split would give a stricter test of future performance.
- Averages are per session, not per site total; sites differ in number of chargers.
- Forecast error (about 18% MAE) is useful for planning but not for exact scheduling.

## 13. Project structure and how to run
See `README.md`. In short: `pip install -r requirements.txt`, place `ChargingRecords.csv` in `data/raw/`, run `python run_pipeline.py`, then `streamlit run dashboard/app.py`.

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

from config import FEATURES_CSV, RESULTS_DIR, RANDOM_STATE

HORIZON = 30       # days to forecast
TEST_DAYS = 30     # last days held out for evaluation


def make_lags(series):
    df = pd.DataFrame({"y": series})
    for lag in (1, 2, 7, 14):
        df[f"lag_{lag}"] = df["y"].shift(lag)
    df["roll7"] = df["y"].shift(1).rolling(7).mean()
    df["dow"] = df.index.dayofweek
    df["month"] = df.index.month
    return df


def main():
    df = pd.read_csv(FEATURES_CSV, parse_dates=["StartDatetime"])
    daily = df.set_index("StartDatetime")["Demand"].resample("D").sum()
    daily = daily.asfreq("D").fillna(0)

    data = make_lags(daily).dropna()
    feats = [c for c in data.columns if c != "y"]
    train, test = data.iloc[:-TEST_DAYS], data.iloc[-TEST_DAYS:]
    model = LGBMRegressor(n_estimators=300, learning_rate=0.05,
                          random_state=RANDOM_STATE, verbose=-1)
    model.fit(train[feats], train["y"])
    pred = model.predict(test[feats])
    rmse = float(np.sqrt(mean_squared_error(test["y"], pred)))
    mae = float(mean_absolute_error(test["y"], pred))
    print(f"Forecast backtest -> MAE={mae:.2f}, RMSE={rmse:.2f}")
    pd.DataFrame({"actual": test["y"], "predicted": pred}).to_csv(
        RESULTS_DIR / "forecast_backtest.csv")
    pd.DataFrame([{"MAE": mae, "RMSE": rmse}]).to_csv(
        RESULTS_DIR / "forecast_metrics.csv", index=False)

    # Refit on everything, then forecast recursively day by day
    model.fit(data[feats], data["y"])
    history = daily.copy()
    out = []
    for _ in range(HORIZON):
        next_day = history.index[-1] + pd.Timedelta(days=1)
        tmp = pd.concat([history, pd.Series([np.nan], index=[next_day])])
        row = make_lags(tmp).iloc[[-1]][feats]
        value = float(max(model.predict(row)[0], 0))
        history.loc[next_day] = value
        out.append((next_day, value))
    pd.DataFrame(out, columns=["date", "forecast"]).to_csv(
        RESULTS_DIR / "forecast_future.csv", index=False)
    daily.rename("demand").to_csv(RESULTS_DIR / "daily_demand.csv")
    print("Forecast saved.")


if __name__ == "__main__":
    main()

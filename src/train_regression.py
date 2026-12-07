import json
import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeRegressor
from xgboost import XGBRegressor

from config import (CATEGORICAL, NUMERIC, MODELS_DIR, RESULTS_DIR,
                    RANDOM_STATE, TEST_SIZE, TARGET_REG)
from preprocessing import load_features, make_preprocessor


def get_models():
    rs = RANDOM_STATE
    return {
        "Linear Regression": (LinearRegression(), True),
        "Decision Tree": (DecisionTreeRegressor(max_depth=10, random_state=rs), False),
        "Random Forest": (RandomForestRegressor(n_estimators=150, max_depth=14,
                                                n_jobs=-1, random_state=rs), False),
        "Gradient Boosting": (GradientBoostingRegressor(random_state=rs), False),
        "XGBoost": (XGBRegressor(n_estimators=300, learning_rate=0.08, max_depth=6,
                                 random_state=rs, n_jobs=-1), False),
        "LightGBM": (LGBMRegressor(n_estimators=300, learning_rate=0.08,
                                   random_state=rs, verbose=-1), False),
    }


def evaluate(y_true, y_pred):
    mse = mean_squared_error(y_true, y_pred)
    return {"MAE": mean_absolute_error(y_true, y_pred), "MSE": mse,
            "RMSE": float(np.sqrt(mse)), "R2": r2_score(y_true, y_pred)}


def main():
    df = load_features()
    X = df[CATEGORICAL + NUMERIC]
    y = df[TARGET_REG]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE)

    rows, fitted = [], {}
    for name, (model, scale) in get_models().items():
        pipe = Pipeline([("prep", make_preprocessor(scale)), ("model", model)])
        pipe.fit(X_train, y_train)
        metrics = evaluate(y_test, pipe.predict(X_test))
        rows.append({"Model": name, **metrics})
        fitted[name] = pipe
        print(f"{name:20s} R2={metrics['R2']:.3f}  RMSE={metrics['RMSE']:.3f}")

    results = pd.DataFrame(rows).sort_values("R2", ascending=False)
    results.to_csv(RESULTS_DIR / "regression_results.csv", index=False)

    best_name = results.iloc[0]["Model"]
    MODELS_DIR.mkdir(exist_ok=True)
    joblib.dump(fitted[best_name], MODELS_DIR / "best_regressor.joblib")
    X_test.to_csv(RESULTS_DIR / "reg_X_test.csv", index=False)
    json.dump({"best_regressor": best_name},
              open(MODELS_DIR / "regression_meta.json", "w"))
    print("Best regressor:", best_name)


if __name__ == "__main__":
    main()

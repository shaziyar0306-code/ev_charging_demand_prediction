import json
import warnings
import joblib
import pandas as pd
from imblearn.over_sampling import ADASYN, SMOTE, RandomOverSampler
from imblearn.pipeline import Pipeline as ImbPipeline
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from config import (CATEGORICAL, NUMERIC, MODELS_DIR, RESULTS_DIR,
                    RANDOM_STATE, TEST_SIZE, TARGET_REG)
from preprocessing import load_features, make_preprocessor

warnings.filterwarnings("ignore", category=FutureWarning)

SVM_MAX_TRAIN = 15000  # SVM is slow on big data, so it trains on a sample


def get_models():
    rs = RANDOM_STATE
    return {
        "Logistic Regression": (LogisticRegression(max_iter=1000), True),
        "Decision Tree": (DecisionTreeClassifier(max_depth=10, random_state=rs), False),
        "Random Forest": (RandomForestClassifier(n_estimators=150, max_depth=14,
                                                 n_jobs=-1, random_state=rs), False),
        "KNN": (KNeighborsClassifier(n_neighbors=15), True),
        "SVM": (SVC(kernel="rbf", probability=True, random_state=rs), True),
        "XGBoost": (XGBClassifier(n_estimators=300, learning_rate=0.08, max_depth=6,
                                  random_state=rs, n_jobs=-1), False),
        "LightGBM": (LGBMClassifier(n_estimators=300, learning_rate=0.08,
                                    random_state=rs, verbose=-1), False),
    }


def evaluate(y_true, y_pred, y_prob):
    return {"Accuracy": accuracy_score(y_true, y_pred),
            "Precision": precision_score(y_true, y_pred),
            "Recall": recall_score(y_true, y_pred),
            "F1": f1_score(y_true, y_pred),
            "ROC_AUC": roc_auc_score(y_true, y_prob)}


def main():
    df = load_features()
    X = df[CATEGORICAL + NUMERIC]
    X_train, X_test, d_train, d_test = train_test_split(
        X, df[TARGET_REG], test_size=TEST_SIZE, random_state=RANDOM_STATE)

    # Threshold = median Demand of the TRAINING set only (no leakage).
    threshold = float(d_train.median())
    y_train = (d_train >= threshold).astype(int)   # 1 = High Demand
    y_test = (d_test >= threshold).astype(int)

    # Check class imbalance
    ratio = y_train.value_counts(normalize=True)
    print("Class distribution (train):\n", ratio.round(3))

    rows, fitted = [], {}
    for name, (model, scale) in get_models().items():
        pipe = ImbPipeline([("prep", make_preprocessor(scale)), ("model", model)])
        Xt, yt = X_train, y_train
        if name == "SVM" and len(Xt) > SVM_MAX_TRAIN:
            Xt = Xt.sample(SVM_MAX_TRAIN, random_state=RANDOM_STATE)
            yt = y_train.loc[Xt.index]
        pipe.fit(Xt, yt)
        pred = pipe.predict(X_test)
        prob = pipe.predict_proba(X_test)[:, 1]
        metrics = evaluate(y_test, pred, prob)
        rows.append({"Model": name, **metrics})
        fitted[name] = pipe
        print(f"{name:20s} F1={metrics['F1']:.3f}  AUC={metrics['ROC_AUC']:.3f}")

    results = pd.DataFrame(rows).sort_values("ROC_AUC", ascending=False)
    results.to_csv(RESULTS_DIR / "classification_results.csv", index=False)
    best_name = results.iloc[0]["Model"]

    # Class-imbalance techniques, compared on the best tree-based model.
    # (With a median split the classes are balanced, so these are expected to
    # make little difference - the comparison documents that.)
    sampler_rows = []
    scale = get_models()[best_name][1]
    samplers = {"None": None,
                "Random Oversampling": RandomOverSampler(random_state=RANDOM_STATE),
                "SMOTE": SMOTE(random_state=RANDOM_STATE),
                "ADASYN": ADASYN(random_state=RANDOM_STATE)}
    for s_name, sampler in samplers.items():
        steps = [("prep", make_preprocessor(scale))]
        if sampler is not None:
            steps.append(("sampler", sampler))
        steps.append(("model", get_models()[best_name][0]))
        pipe = ImbPipeline(steps)
        try:
            pipe.fit(X_train, y_train)
            m = evaluate(y_test, pipe.predict(X_test), pipe.predict_proba(X_test)[:, 1])
            sampler_rows.append({"Sampler": s_name, "Model": best_name, **m})
        except Exception as exc:  # ADASYN can fail if classes are already balanced
            sampler_rows.append({"Sampler": s_name, "Model": best_name,
                                 "Accuracy": None, "Precision": None, "Recall": None,
                                 "F1": None, "ROC_AUC": None})
            print(f"{s_name} skipped: {exc}")
    pd.DataFrame(sampler_rows).to_csv(RESULTS_DIR / "imbalance_results.csv", index=False)

    MODELS_DIR.mkdir(exist_ok=True)
    joblib.dump(fitted[best_name], MODELS_DIR / "best_classifier.joblib")
    X_test.to_csv(RESULTS_DIR / "clf_X_test.csv", index=False)
    json.dump({"best_classifier": best_name, "demand_threshold": threshold,
               "class_balance": {str(k): float(v) for k, v in ratio.items()}},
              open(MODELS_DIR / "classification_meta.json", "w"), indent=2)
    print("Best classifier:", best_name, "| threshold:", round(threshold, 3))


if __name__ == "__main__":
    main()
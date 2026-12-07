import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from lime.lime_tabular import LimeTabularExplainer

from config import FIGURES_DIR, MODELS_DIR, RESULTS_DIR, RANDOM_STATE

SHAP_SAMPLE = 500


def feature_names(prep):
    return [n.split("__", 1)[-1] for n in prep.get_feature_names_out()]


def explain_one(kind, mode):
    """kind: 'regressor' or 'classifier'; mode: 'regression' or 'classification'."""
    pipe = joblib.load(MODELS_DIR / f"best_{kind}.joblib")
    prefix = "reg" if kind == "regressor" else "clf"
    X_test = pd.read_csv(RESULTS_DIR / f"{prefix}_X_test.csv")
    for col in ["ChargerCompany", "ChargerType"]:
        X_test[col] = X_test[col].astype(str)

    prep = pipe.named_steps["prep"]
    model = pipe.named_steps["model"]
    names = feature_names(prep)
    sample = X_test.sample(min(SHAP_SAMPLE, len(X_test)), random_state=RANDOM_STATE)
    Xs = prep.transform(sample)

    # ---- Feature importance (built into most models) ----
    if hasattr(model, "feature_importances_"):
        imp = pd.Series(model.feature_importances_, index=names).sort_values(ascending=False)
    elif hasattr(model, "coef_"):
        imp = pd.Series(np.abs(np.ravel(model.coef_)), index=names).sort_values(ascending=False)
    else:
        imp = None
    if imp is not None:
        imp.to_csv(RESULTS_DIR / f"{mode}_feature_importance.csv", header=["importance"])
        plt.figure(figsize=(7, 5))
        imp.head(15)[::-1].plot.barh()
        plt.title(f"Feature importance ({mode})")
        plt.tight_layout()
        plt.savefig(FIGURES_DIR / f"{mode}_feature_importance.png", dpi=110)
        plt.close()

    # ---- SHAP ----
    try:
        if hasattr(model, "coef_"):       # linear models
            explainer = shap.LinearExplainer(model, prep.transform(X_test))
        else:                             # tree-based models
            explainer = shap.TreeExplainer(model)
        sv = explainer.shap_values(Xs)
        if isinstance(sv, list):          # older shap: list per class
            sv = sv[-1]
        sv = np.asarray(sv)
        if sv.ndim == 3:                  # newer shap: (n, features, classes)
            sv = sv[:, :, -1]
        shap.summary_plot(sv, Xs, feature_names=names, show=False)
        plt.tight_layout()
        plt.savefig(FIGURES_DIR / f"{mode}_shap_summary.png", dpi=110, bbox_inches="tight")
        plt.close()
    except Exception as exc:
        print(f"SHAP skipped for {mode}: {exc}")

    # ---- LIME (explain one test session) ----
    X_train_like = prep.transform(X_test)
    lime_exp = LimeTabularExplainer(
        X_train_like, feature_names=names, mode=mode,
        class_names=["Normal Demand", "High Demand"] if mode == "classification" else None,
        random_state=RANDOM_STATE)
    row = Xs[0]
    if mode == "classification":
        exp = lime_exp.explain_instance(row, lambda a: model.predict_proba(a), num_features=10)
    else:
        exp = lime_exp.explain_instance(row, lambda a: model.predict(a), num_features=10)
    exp.save_to_file(str(FIGURES_DIR / f"{mode}_lime.html"))
    pd.DataFrame(exp.as_list(), columns=["feature_rule", "weight"]).to_csv(
        RESULTS_DIR / f"{mode}_lime.csv", index=False)
    print(f"Explainability outputs saved for {mode}")


def main():
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    explain_one("regressor", "regression")
    explain_one("classifier", "classification")


if __name__ == "__main__":
    main()

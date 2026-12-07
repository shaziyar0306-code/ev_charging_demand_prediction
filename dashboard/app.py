import json
import sys
from pathlib import Path

import joblib
import pandas as pd
import plotly.express as px
import streamlit as st
import streamlit.components.v1 as components

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from config import FEATURES_CSV, FIGURES_DIR, MODELS_DIR, RESULTS_DIR  # noqa: E402

st.set_page_config(page_title="EV Charging Demand", page_icon="🔌", layout="wide")


# ---------- Loading helpers (cached) ----------
@st.cache_data
def load_data():
    return pd.read_csv(FEATURES_CSV, parse_dates=["StartDatetime"])


@st.cache_resource
def load_model(name):
    return joblib.load(MODELS_DIR / name)


def read_csv(name):
    path = RESULTS_DIR / name
    return pd.read_csv(path) if path.exists() else None


def show_image(name, caption=None):
    path = FIGURES_DIR / name
    if path.exists():
        st.image(str(path), caption=caption, width="stretch")
    else:
        st.info(f"{name} not found. Run python run_pipeline.py first.")


if not FEATURES_CSV.exists():
    st.error("Processed data not found. Run `python run_pipeline.py` first.")
    st.stop()

df = load_data()

# ---------- Sidebar filters ----------
st.sidebar.title("🔌 Filters")
locations = st.sidebar.multiselect("Location", sorted(df["Location"].unique()),
                                   default=sorted(df["Location"].unique()))
types = st.sidebar.multiselect("Charger type", sorted(df["ChargerType"].unique()),
                               default=sorted(df["ChargerType"].unique()))
companies = st.sidebar.multiselect("Charger company", sorted(df["ChargerCompany"].unique()),
                                   default=sorted(df["ChargerCompany"].unique()))
min_d, max_d = df["StartDatetime"].min().date(), df["StartDatetime"].max().date()
date_range = st.sidebar.date_input("Date range", (min_d, max_d), min_value=min_d, max_value=max_d)

fdf = df[df["Location"].isin(locations) & df["ChargerType"].isin(types)
         & df["ChargerCompany"].isin(companies)]
if isinstance(date_range, tuple) and len(date_range) == 2:
    start, end = pd.to_datetime(date_range[0]), pd.to_datetime(date_range[1]) + pd.Timedelta(days=1)
    fdf = fdf[(fdf["StartDatetime"] >= start) & (fdf["StartDatetime"] < end)]

st.title("EV Charging Demand Prediction & Usage Pattern Analysis")
tabs = st.tabs(["Overview", "Demand Analysis", "Time Trends", "Predict",
                "Model Comparison", "Explainability", "Forecast"])

# ---------- 1. Overview ----------
with tabs[0]:
    if fdf.empty:
        st.warning("No data for the selected filters.")
    else:
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Sessions", f"{len(fdf):,}")
        c2.metric("Total demand", f"{fdf['Demand'].sum():,.0f}")
        c3.metric("Avg demand / session", f"{fdf['Demand'].mean():.2f}")
        c4.metric("Avg duration (h)", f"{fdf['Duration'].mean():.2f}")
        c5.metric("Unique users", f"{fdf['UserID'].nunique():,}")
        st.subheader("Sample of the data")
        st.dataframe(fdf.head(100), width="stretch")

# ---------- 2. Demand analysis ----------
with tabs[1]:
    if not fdf.empty:
        a, b = st.columns(2)
        by_loc = fdf.groupby("Location")["Demand"].mean().reset_index()
        a.plotly_chart(px.bar(by_loc, x="Location", y="Demand",
                              title="Average demand by location"), width="stretch")
        by_type = fdf.groupby("ChargerType")["Demand"].mean().reset_index()
        b.plotly_chart(px.bar(by_type, x="ChargerType", y="Demand",
                              title="Average demand by charger type"), width="stretch")
        c, d = st.columns(2)
        by_comp = fdf.groupby("ChargerCompany")["Demand"].mean().reset_index()
        c.plotly_chart(px.bar(by_comp, x="ChargerCompany", y="Demand",
                              title="Average demand by company"), width="stretch")
        top = (fdf.groupby("ChargerID")["Demand"].agg(["count", "sum"]).reset_index()
               .sort_values("sum", ascending=False).head(15))
        d.plotly_chart(px.bar(top, x="ChargerID", y="sum", title="Top 15 chargers by total demand",
                              labels={"sum": "Total demand"}), width="stretch")

# ---------- 3. Time trends ----------
with tabs[2]:
    if not fdf.empty:
        daily = fdf.set_index("StartDatetime")["Demand"].resample("D").sum().reset_index()
        st.plotly_chart(px.line(daily, x="StartDatetime", y="Demand",
                                title="Daily total demand"), width="stretch")
        a, b = st.columns(2)
        hour = fdf.groupby("Hour")["Demand"].mean().reset_index()
        a.plotly_chart(px.line(hour, x="Hour", y="Demand", markers=True,
                               title="Average demand by hour"), width="stretch")
        heat = fdf.pivot_table(index="DayOfWeek", columns="Hour", values="Demand", aggfunc="mean")
        b.plotly_chart(px.imshow(heat, aspect="auto", color_continuous_scale="YlOrRd",
                                 title="Demand: day of week (0=Mon) x hour"),
                       width="stretch")

# ---------- 4. Predict ----------
with tabs[3]:
    st.subheader("Predict demand for a charging session")
    reg_path, clf_path = MODELS_DIR / "best_regressor.joblib", MODELS_DIR / "best_classifier.joblib"
    if not (reg_path.exists() and clf_path.exists()):
        st.info("Train the models first: python run_pipeline.py")
    else:
        meta = json.load(open(MODELS_DIR / "classification_meta.json"))
        c1, c2, c3 = st.columns(3)
        loc = c1.selectbox("Location", sorted(df["Location"].unique()))
        ctype = c2.selectbox("Charger type", sorted(df["ChargerType"].unique()))
        comp = c3.selectbox("Charger company", sorted(df["ChargerCompany"].unique()))
        d1, d2 = st.columns(2)
        date = d1.date_input("Session date", df["StartDatetime"].max().date())
        time = d2.time_input("Start time", pd.to_datetime("18:00").time())
        e1, e2, e3 = st.columns(3)
        user_sessions = e1.number_input("User's past sessions", 0, 1000, 5)
        user_avg = e2.number_input("User's past average demand", 0.0, 500.0,
                                   float(df["Demand"].mean()))
        charger_sessions = e3.number_input("Charger's past sessions", 0, 100000, 500)

        ts = pd.Timestamp.combine(date, time)
        hour = ts.hour
        tod = 0 if 5 <= hour < 12 else 1 if 12 <= hour < 17 else 2 if 17 <= hour < 21 else 3
        row = pd.DataFrame([{
            "Location": loc, "ChargerCompany": str(comp), "ChargerType": str(ctype),
            "Hour": hour, "Day": ts.day, "Month": ts.month, "DayOfWeek": ts.dayofweek,
            "IsWeekend": int(ts.dayofweek >= 5), "TimeOfDay_code": tod,
            "UserPastSessions": user_sessions, "UserPastAvgDemand": user_avg,
            "ChargerPastSessions": charger_sessions}])
        if "Duration" in df.columns and "Duration" in load_model("best_regressor.joblib") \
                .named_steps["prep"].feature_names_in_:
            row["Duration"] = df["Duration"].mean()

        if st.button("Predict", type="primary"):
            pred = float(load_model("best_regressor.joblib").predict(row)[0])
            prob = float(load_model("best_classifier.joblib").predict_proba(row)[0, 1])
            r1, r2 = st.columns(2)
            r1.metric("Predicted demand", f"{pred:.2f}")
            label = "High Demand" if prob >= 0.5 else "Normal Demand"
            r2.metric("Demand category", label, f"{prob * 100:.1f}% chance of high demand")
            st.caption(f"High Demand means demand >= {meta['demand_threshold']:.2f} "
                       "(median of the training data).")

# ---------- 5. Model comparison ----------
with tabs[4]:
    reg, clf, imb = (read_csv("regression_results.csv"), read_csv("classification_results.csv"),
                     read_csv("imbalance_results.csv"))
    if reg is not None:
        st.subheader("Regression models")
        st.dataframe(reg.style.format({c: "{:.3f}" for c in reg.columns if c != "Model"})
                     .highlight_max(subset=["R2"], color="#c6efce")
                     .highlight_min(subset=["MAE", "MSE", "RMSE"], color="#c6efce"),
                     width="stretch")
        st.plotly_chart(px.bar(reg, x="Model", y="R2", title="R² by model"),
                        width="stretch")
    if clf is not None:
        st.subheader("Classification models")
        st.dataframe(clf.style.format({c: "{:.3f}" for c in clf.columns if c != "Model"})
                     .highlight_max(subset=["Accuracy", "Precision", "Recall", "F1", "ROC_AUC"],
                                    color="#c6efce"), width="stretch")
        st.plotly_chart(px.bar(clf, x="Model", y=["F1", "ROC_AUC"], barmode="group",
                               title="F1 and ROC-AUC by model"), width="stretch")
    if imb is not None:
        st.subheader("Class-imbalance techniques")
        st.dataframe(imb, width="stretch")
        meta_path = MODELS_DIR / "classification_meta.json"
        if meta_path.exists():
            st.caption(f"Class balance (train): {json.load(open(meta_path))['class_balance']}")

# ---------- 6. Explainability ----------
with tabs[5]:
    st.subheader("Feature importance")
    a, b = st.columns(2)
    with a:
        show_image("regression_feature_importance.png", "Regression")
    with b:
        show_image("classification_feature_importance.png", "Classification")
    st.subheader("SHAP summary")
    a, b = st.columns(2)
    with a:
        show_image("regression_shap_summary.png", "Regression")
    with b:
        show_image("classification_shap_summary.png", "Classification")
    st.subheader("LIME explanation for one session")
    which = st.radio("Model", ["regression", "classification"], horizontal=True)
    lime_html = FIGURES_DIR / f"{which}_lime.html"
    lime_csv = read_csv(f"{which}_lime.csv")
    if lime_csv is not None:
        lime_csv["direction"] = lime_csv["weight"].apply(lambda w: "pushes up" if w > 0 else "pushes down")
        st.plotly_chart(px.bar(lime_csv.iloc[::-1], x="weight", y="feature_rule", color="direction",
                               orientation="h", title="LIME: top features for one test session"),
                        width="stretch")
    if lime_html.exists():
        with st.expander("Full LIME report"):
            components.html(lime_html.read_text(encoding="utf-8"), height=420, scrolling=True)

# ---------- 7. Forecast ----------
with tabs[6]:
    daily = read_csv("daily_demand.csv")
    future = read_csv("forecast_future.csv")
    back = read_csv("forecast_backtest.csv")
    metrics = read_csv("forecast_metrics.csv")
    if daily is not None and future is not None:
        daily.columns = ["date", "demand"]
        recent = daily.tail(90)
        fig = px.line(recent, x="date", y="demand", title="Daily demand: last 90 days and 30-day forecast")
        fig.add_scatter(x=future["date"], y=future["forecast"], mode="lines", name="Forecast",
                        line=dict(dash="dash"))
        st.plotly_chart(fig, width="stretch")
    if metrics is not None:
        st.metric("Backtest RMSE (last 30 days)", f"{metrics.loc[0, 'RMSE']:.1f}")
    if back is not None:
        st.subheader("Backtest: actual vs predicted")
        st.plotly_chart(px.line(back, x=back.columns[0], y=["actual", "predicted"]),
                        width="stretch")

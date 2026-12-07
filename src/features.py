"""Step 4: Feature engineering."""
import pandas as pd
from config import CLEAN_CSV, FEATURES_CSV


def time_of_day(hour):
    if 5 <= hour < 12:
        return "Morning"
    if 12 <= hour < 17:
        return "Afternoon"
    if 17 <= hour < 21:
        return "Evening"
    return "Night"


def build_features(df):
    df = df.copy()
    df["StartDatetime"] = pd.to_datetime(df["StartDatetime"])
    dt = df["StartDatetime"]
    df["Hour"] = dt.dt.hour
    df["Day"] = dt.dt.day
    df["Month"] = dt.dt.month
    df["DayOfWeek"] = dt.dt.dayofweek
    df["IsWeekend"] = (df["DayOfWeek"] >= 5).astype(int)
    df["TimeOfDay"] = df["Hour"].apply(time_of_day)
    df["TimeOfDay_code"] = df["TimeOfDay"].map(
        {"Morning": 0, "Afternoon": 1, "Evening": 2, "Night": 3})

    # Historical usage features use only PAST sessions (shift before aggregating)
    # so that a session's own Demand never leaks into its features.
    df = df.sort_values("StartDatetime").reset_index(drop=True)
    df["UserPastSessions"] = df.groupby("UserID").cumcount()
    df["UserPastAvgDemand"] = df.groupby("UserID")["Demand"].transform(
        lambda s: s.shift().expanding().mean())
    global_past_mean = df["Demand"].expanding().mean().shift()
    df["UserPastAvgDemand"] = df["UserPastAvgDemand"].fillna(global_past_mean)
    df["UserPastAvgDemand"] = df["UserPastAvgDemand"].fillna(df["Demand"].mean())
    df["ChargerPastSessions"] = df.groupby("ChargerID").cumcount()
    return df


def main():
    df = pd.read_csv(CLEAN_CSV)
    out = build_features(df)
    out.to_csv(FEATURES_CSV, index=False)
    print("Features saved:", out.shape)


if __name__ == "__main__":
    main()

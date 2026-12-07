import pandas as pd
from config import RAW_CSV, CLEAN_CSV


def load_raw():
    return pd.read_csv(RAW_CSV)


def clean(df):
    df = df.copy()
    df = df.drop_duplicates()

    # Parse datetimes (build them from day + time if needed)
    if "StartDatetime" not in df.columns:
        df["StartDatetime"] = df["StartDay"].astype(str) + " " + df["StartTime"].astype(str)
    if "EndDatetime" not in df.columns:
        df["EndDatetime"] = df["EndDay"].astype(str) + " " + df["EndTime"].astype(str)
    df["StartDatetime"] = pd.to_datetime(df["StartDatetime"], errors="coerce")
    df["EndDatetime"] = pd.to_datetime(df["EndDatetime"], errors="coerce")

    for col in ["Demand", "Duration"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=["StartDatetime", "Demand"])
    df["Duration"] = df["Duration"].fillna(
        (df["EndDatetime"] - df["StartDatetime"]).dt.total_seconds() / 3600)
    df["Location"] = df["Location"].fillna("unknown").astype(str).str.lower().str.strip()

    df = df[(df["Demand"] > 0) & (df["Duration"] > 0)]

    # Outliers: cap at the 99th percentile (winsorize)
    for col in ["Demand", "Duration"]:
        df[col] = df[col].clip(upper=df[col].quantile(0.99))

    return df.sort_values("StartDatetime").reset_index(drop=True)


def main():
    raw = load_raw()
    print("Raw shape:", raw.shape)
    print(raw.isna().sum())
    df = clean(raw)
    CLEAN_CSV.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(CLEAN_CSV, index=False)
    print("Clean shape:", df.shape, "-> saved to", CLEAN_CSV)


if __name__ == "__main__":
    main()

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from config import FEATURES_CSV, FIGURES_DIR


def save(name):
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / f"eda_{name}.png", dpi=110)
    plt.close()


def main():
    df = pd.read_csv(FEATURES_CSV, parse_dates=["StartDatetime"])
    sns.set_theme(style="whitegrid")

    plt.figure(figsize=(7, 4))
    sns.histplot(df["Demand"], bins=40, kde=True)
    plt.title("Distribution of charging demand")
    save("demand_distribution")

    plt.figure(figsize=(7, 4))
    df.groupby("Location")["Demand"].mean().sort_values().plot.barh()
    plt.title("Average demand by location")
    save("demand_by_location")

    plt.figure(figsize=(7, 4))
    sns.boxplot(data=df, x="ChargerType", y="Demand")
    plt.title("Demand by charger type")
    save("demand_by_charger_type")

    plt.figure(figsize=(7, 4))
    df.groupby("ChargerCompany")["Demand"].mean().plot.bar()
    plt.title("Average demand by charger company")
    save("demand_by_company")

    plt.figure(figsize=(7, 4))
    df.groupby("Hour")["Demand"].mean().plot(marker="o")
    plt.title("Average demand by hour of day")
    save("demand_by_hour")

    pivot = df.pivot_table(index="DayOfWeek", columns="Hour", values="Demand", aggfunc="mean")
    plt.figure(figsize=(10, 4))
    sns.heatmap(pivot, cmap="YlOrRd")
    plt.title("Average demand: day of week (0=Mon) vs hour")
    save("heatmap_day_hour")

    plt.figure(figsize=(7, 5))
    num = df.select_dtypes("number").drop(columns=["UserID", "ChargerID"], errors="ignore")
    sns.heatmap(num.corr(), annot=True, fmt=".2f", cmap="coolwarm", annot_kws={"size": 7})
    plt.title("Correlation matrix")
    save("correlation")
    print("EDA figures saved to", FIGURES_DIR)


if __name__ == "__main__":
    main()

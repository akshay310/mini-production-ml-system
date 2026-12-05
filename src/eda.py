import logging

import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns

from src.config import DATA_DIR, PLOTS_DIR, RESULTS_DIR

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)

logger = logging.getLogger(__name__)

sns.set_theme(style="whitegrid")

COLORS = ["#4472C4", "#ED7D31"]


def save_plot(filename):

    plt.tight_layout()

    plt.savefig(
        PLOTS_DIR / filename,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    logger.info("Plot saved: %s", filename)


def plot_class_distribution(df):

    counts = (
        df["Churn"]
        .value_counts()
        .reindex([0, 1])
    )

    plt.figure(figsize=(7, 5))

    bars = plt.bar(
        ["Retained", "Churned"],
        counts.values,
        color=COLORS
    )

    for bar, count in zip(bars, counts.values):

        percentage = count / len(df) * 100

        plt.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{count:,} ({percentage:.2f}%)",
            ha="center",
            va="bottom"
        )

    plt.title("Customer Churn Class Distribution")
    plt.ylabel("Number of Customers")
    plt.ylim(0, counts.max() * 1.15)

    save_plot("01_class_distribution.png")


def plot_contract_churn(df):

    churn_rates = (
        df.groupby("Contract")["Churn"]
        .mean()
        .mul(100)
        .sort_values(ascending=False)
    )

    plt.figure(figsize=(8, 5))

    bars = plt.bar(
        churn_rates.index,
        churn_rates.values,
        color="#4472C4"
    )

    for bar, value in zip(bars, churn_rates.values):

        plt.text(
            bar.get_x() + bar.get_width() / 2,
            value,
            f"{value:.1f}%",
            ha="center",
            va="bottom"
        )

    plt.title("Churn Rate by Contract Type")
    plt.ylabel("Churn Rate (%)")
    plt.xlabel("Contract Type")
    plt.ylim(0, churn_rates.max() * 1.2)

    save_plot("02_contract_churn.png")


def plot_tenure_distribution(df):

    plt.figure(figsize=(9, 5))

    sns.histplot(
        data=df,
        x="tenure",
        hue="Churn",
        bins=24,
        stat="density",
        common_norm=False,
        element="step",
        palette=COLORS
    )

    plt.title("Customer Tenure by Churn Status")
    plt.xlabel("Tenure (Months)")
    plt.ylabel("Density")

    save_plot("03_tenure_distribution.png")


def plot_monthly_charges(df):

    plot_df = df.copy()

    plot_df["Churn Status"] = plot_df["Churn"].map({
        0: "Retained",
        1: "Churned"
    })

    plt.figure(figsize=(7, 5))

    sns.boxplot(
        data=plot_df,
        x="Churn Status",
        y="MonthlyCharges",
        hue="Churn Status",
        palette=COLORS,
        legend=False
    )

    plt.title("Monthly Charges by Churn Status")
    plt.ylabel("Monthly Charges")

    save_plot("04_monthly_charges.png")


def plot_payment_method_churn(df):

    churn_rates = (
        df.groupby("PaymentMethod")["Churn"]
        .mean()
        .mul(100)
        .sort_values()
    )

    plt.figure(figsize=(9, 5))

    bars = plt.barh(
        churn_rates.index,
        churn_rates.values,
        color="#4472C4"
    )

    for bar, value in zip(bars, churn_rates.values):

        plt.text(
            value + 0.5,
            bar.get_y() + bar.get_height() / 2,
            f"{value:.1f}%",
            va="center"
        )

    plt.title("Churn Rate by Payment Method")
    plt.xlabel("Churn Rate (%)")
    plt.xlim(0, churn_rates.max() * 1.2)

    save_plot("05_payment_method_churn.png")


def plot_correlation_matrix(df):

    columns = [
        "tenure",
        "MonthlyCharges",
        "TotalCharges",
        "Churn"
    ]

    correlation = df[columns].corr()

    plt.figure(figsize=(7, 6))

    sns.heatmap(
        correlation,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0,
        vmin=-1,
        vmax=1
    )

    plt.title("Numerical Feature Correlation Matrix")

    save_plot("06_correlation_matrix.png")


def plot_missing_values(df):

    missing = df.isna().sum()
    missing = missing[missing > 0]

    plt.figure(figsize=(8, 4))

    if missing.empty:

        plt.text(
            0.5,
            0.5,
            "No missing values detected",
            ha="center",
            va="center"
        )

        plt.axis("off")

    else:

        bars = plt.bar(
            missing.index,
            missing.values,
            color="#ED7D31"
        )

        for bar, count in zip(bars, missing.values):

            plt.text(
                bar.get_x() + bar.get_width() / 2,
                count,
                str(count),
                ha="center",
                va="bottom"
            )

        plt.ylabel("Missing Records")
        plt.ylim(0, missing.max() * 1.2)

    plt.title("Training Data Missing Values")

    save_plot("07_missing_values.png")


def main():

    train_path = DATA_DIR / "train.csv"

    if not train_path.exists():
        raise FileNotFoundError(
            "Run python -m src.data_pipeline first"
        )

    df = pd.read_csv(train_path)

    logger.info(
        "Performing EDA on %d training records",
        len(df)
    )

    plot_class_distribution(df)
    plot_contract_churn(df)
    plot_tenure_distribution(df)
    plot_monthly_charges(df)
    plot_payment_method_churn(df)
    plot_correlation_matrix(df)
    plot_missing_values(df)

    df.describe(include="all").transpose().to_csv(
        RESULTS_DIR / "training_descriptive_statistics.csv"
    )

    logger.info("Exploratory Data Analysis completed")


if __name__ == "__main__":
    main()

import json

import joblib
import numpy as np
import pandas as pd

from scipy.stats import ks_2samp

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt

from src.config import (
    DATA_DIR,
    ARTIFACTS_DIR,
    RESULTS_DIR,
    PLOTS_DIR,
    MODEL_PATH,
    FEATURE_COLUMNS,
    NUMERICAL_FEATURES,
    CATEGORICAL_FEATURES,
    RANDOM_STATE
)


EPSILON = 1e-6


def load_data(name):

    return pd.read_csv(
        DATA_DIR / f"{name}.csv",
        dtype={
            column: str
            for column in CATEGORICAL_FEATURES
        }
    )


def calculate_psi(expected, actual):

    expected = np.asarray(
        expected,
        dtype=float
    )

    actual = np.asarray(
        actual,
        dtype=float
    )

    expected = np.clip(
        expected,
        EPSILON,
        None
    )

    actual = np.clip(
        actual,
        EPSILON,
        None
    )

    expected = expected / expected.sum()

    actual = actual / actual.sum()

    return float(
        np.sum(
            (actual - expected)
            * np.log(actual / expected)
        )
    )


def get_drift_status(psi):

    if psi >= 0.25:
        return "SIGNIFICANT"

    if psi >= 0.10:
        return "MODERATE"

    return "STABLE"


def build_numerical_reference(series):

    values = series.dropna().to_numpy()

    edges = np.unique(
        np.quantile(
            values,
            np.linspace(0, 1, 11)
        )
    )

    # Include values outside the training range.
    internal_edges = edges[1:-1]

    bins = np.concatenate(
        [
            [-np.inf],
            internal_edges,
            [np.inf]
        ]
    )

    counts, _ = np.histogram(
        values,
        bins=bins
    )

    proportions = counts / counts.sum()

    return bins, proportions


def numerical_drift(reference, incoming):

    bins, expected = (
        build_numerical_reference(reference)
    )

    incoming_values = incoming.dropna()

    counts, _ = np.histogram(
        incoming_values,
        bins=bins
    )

    if counts.sum() == 0:

        return {
            "psi": None,
            "ks_statistic": None,
            "ks_pvalue": None,
            "status": "INSUFFICIENT_DATA"
        }

    actual = counts / counts.sum()

    psi = calculate_psi(
        expected,
        actual
    )

    ks = ks_2samp(
        reference.dropna(),
        incoming_values
    )

    return {
        "psi": psi,
        "ks_statistic": float(ks.statistic),
        "ks_pvalue": float(ks.pvalue),
        "status": get_drift_status(psi)
    }


def categorical_drift(reference, incoming):

    reference = reference.fillna(
        "__MISSING__"
    ).astype(str)

    incoming = incoming.fillna(
        "__MISSING__"
    ).astype(str)

    categories = sorted(
        set(reference.unique())
        | set(incoming.unique())
    )

    expected = (
        reference.value_counts(normalize=True)
        .reindex(categories, fill_value=0)
        .to_numpy()
    )

    actual = (
        incoming.value_counts(normalize=True)
        .reindex(categories, fill_value=0)
        .to_numpy()
    )

    psi = calculate_psi(
        expected,
        actual
    )

    return {
        "psi": psi,
        "ks_statistic": None,
        "ks_pvalue": None,
        "status": get_drift_status(psi)
    }


def simulate_drift(df):

    drifted = df.copy()

    rng = np.random.default_rng(
        RANDOM_STATE
    )

    # Scenario 1: increase monthly charges.
    drifted["MonthlyCharges"] = (
        drifted["MonthlyCharges"] * 1.30
    )

    # Scenario 2: population shifts toward
    # newer customers.
    drifted["tenure"] = (
        drifted["tenure"] * 0.60
    ).round().astype(int)

    # Scenario 3: more month-to-month contracts.
    selected = rng.choice(
        drifted.index,
        size=int(len(drifted) * 0.35),
        replace=False
    )

    drifted.loc[
        selected,
        "Contract"
    ] = "Month-to-month"

    # Scenario 4: new internet service category.
    selected = rng.choice(
        drifted.index,
        size=int(len(drifted) * 0.10),
        replace=False
    )

    drifted.loc[
        selected,
        "InternetService"
    ] = "Satellite"

    # Scenario 5: increased missing values.
    selected = rng.choice(
        drifted.index,
        size=int(len(drifted) * 0.08),
        replace=False
    )

    drifted.loc[
        selected,
        "TotalCharges"
    ] = np.nan

    return drifted


def compare_populations(
    reference,
    incoming,
    scenario
):

    results = []

    for column in FEATURE_COLUMNS:

        if column in NUMERICAL_FEATURES:

            metrics = numerical_drift(
                reference[column],
                incoming[column]
            )

            feature_type = "Numerical"

        else:

            metrics = categorical_drift(
                reference[column],
                incoming[column]
            )

            feature_type = "Categorical"

        reference_missing = float(
            reference[column].isna().mean()
        )

        incoming_missing = float(
            incoming[column].isna().mean()
        )

        results.append({
            "scenario": scenario,
            "feature": column,
            "feature_type": feature_type,
            **metrics,
            "reference_missing_rate": reference_missing,
            "incoming_missing_rate": incoming_missing,
            "missing_rate_change_pp": (
                incoming_missing - reference_missing
            ) * 100
        })

    return pd.DataFrame(results)


def build_reference_artifact(train):

    reference = {
        "numerical": {},
        "categorical": {},
        "missing_rates": {}
    }

    for column in NUMERICAL_FEATURES:

        bins, proportions = (
            build_numerical_reference(train[column])
        )

        reference["numerical"][column] = {
            "internal_bin_edges": (
                bins[1:-1].tolist()
            ),
            "expected_proportions": (
                proportions.tolist()
            )
        }

    for column in CATEGORICAL_FEATURES:

        reference["categorical"][column] = (
            train[column]
            .fillna("__MISSING__")
            .astype(str)
            .value_counts(normalize=True)
            .to_dict()
        )

    for column in FEATURE_COLUMNS:

        reference["missing_rates"][column] = float(
            train[column].isna().mean()
        )

    return reference


def prediction_drift(
    pipeline,
    threshold,
    reference,
    incoming,
    scenario
):

    reference_scores = pipeline.predict_proba(
        reference[FEATURE_COLUMNS]
    )[:, 1]

    incoming_scores = pipeline.predict_proba(
        incoming[FEATURE_COLUMNS]
    )[:, 1]

    metrics = numerical_drift(
        pd.Series(reference_scores),
        pd.Series(incoming_scores)
    )

    reference_rate = float(
        np.mean(reference_scores >= threshold)
    )

    incoming_rate = float(
        np.mean(incoming_scores >= threshold)
    )

    result = {
        "scenario": scenario,
        **metrics,
        "reference_mean_score": float(
            np.mean(reference_scores)
        ),
        "incoming_mean_score": float(
            np.mean(incoming_scores)
        ),
        "reference_predicted_churn_rate": (
            reference_rate
        ),
        "incoming_predicted_churn_rate": (
            incoming_rate
        ),
        "predicted_churn_rate_change_pp": (
            incoming_rate - reference_rate
        ) * 100
    }

    return result, reference_scores, incoming_scores


def generate_plots(
    comparison,
    reference_scores,
    normal_scores,
    drifted_scores
):

    pivot = comparison.pivot(
        index="feature",
        columns="scenario",
        values="psi"
    )

    pivot = pivot.sort_values(
        "Simulated Drift"
    )

    ax = pivot.plot(
        kind="barh",
        figsize=(10, 9),
        color=["#4472C4", "#ED7D31"]
    )

    ax.axvline(
        0.10,
        color="orange",
        linestyle="--",
        label="Moderate drift threshold"
    )

    ax.axvline(
        0.25,
        color="red",
        linestyle="--",
        label="Significant drift threshold"
    )

    ax.set_xlabel("Population Stability Index")
    ax.set_title("Feature Drift Comparison")

    plt.legend()
    plt.tight_layout()

    plt.savefig(
        PLOTS_DIR / "19_feature_drift_comparison.png",
        dpi=300
    )

    plt.close()

    plt.figure(figsize=(9, 5))

    bins = np.linspace(0, 1, 21)

    for name, scores in [
        ("Training Reference", reference_scores),
        ("Normal Incoming", normal_scores),
        ("Simulated Drift", drifted_scores)
    ]:

        plt.hist(
            scores,
            bins=bins,
            density=True,
            histtype="step",
            linewidth=2,
            label=name
        )

    plt.xlabel("Churn Risk Score")
    plt.ylabel("Density")
    plt.title("Prediction Score Distribution Drift")
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        PLOTS_DIR / "20_prediction_score_drift.png",
        dpi=300
    )

    plt.close()


def main():

    train = load_data("train")

    normal = load_data("test")

    drifted = simulate_drift(normal)

    # Synthetic modified data must not retain
    # original labels as if they were valid.
    drifted.drop(
        columns=["Churn"],
        errors="ignore"
    ).to_csv(
        DATA_DIR / "simulated_drift.csv",
        index=False
    )

    normal_results = compare_populations(
        train,
        normal,
        "Normal Incoming"
    )

    drifted_results = compare_populations(
        train,
        drifted,
        "Simulated Drift"
    )

    comparison = pd.concat(
        [normal_results, drifted_results],
        ignore_index=True
    )

    comparison.to_csv(
        RESULTS_DIR / "feature_drift_results.csv",
        index=False
    )

    reference_artifact = build_reference_artifact(
        train
    )

    artifact = joblib.load(MODEL_PATH)

    pipeline = artifact["pipeline"]

    threshold = artifact["threshold"]

    normal_prediction, reference_scores, normal_scores = (
        prediction_drift(
            pipeline,
            threshold,
            train,
            normal,
            "Normal Incoming"
        )
    )

    drifted_prediction, _, drifted_scores = (
        prediction_drift(
            pipeline,
            threshold,
            train,
            drifted,
            "Simulated Drift"
        )
    )

    score_bins, score_proportions = (
        build_numerical_reference(
            pd.Series(reference_scores)
        )
    )

    reference_artifact["prediction_scores"] = {
        "internal_bin_edges": (
            score_bins[1:-1].tolist()
        ),
        "expected_proportions": (
            score_proportions.tolist()
        )
    }

    reference_artifact["model_version"] = (
        artifact["model_version"]
    )

    with open(
        ARTIFACTS_DIR / "drift_reference.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            reference_artifact,
            file,
            indent=4,
            allow_nan=False
        )

    summary = {
        "model_version": artifact["model_version"],
        "reference_records": len(train),
        "incoming_records": len(normal),
        "simulated_drift_records": len(drifted),
        "normal_significant_drift_features": (
            normal_results.loc[
                normal_results["status"] == "SIGNIFICANT",
                "feature"
            ].tolist()
        ),
        "simulated_significant_drift_features": (
            drifted_results.loc[
                drifted_results["status"] == "SIGNIFICANT",
                "feature"
            ].tolist()
        ),
        "prediction_drift": [
            normal_prediction,
            drifted_prediction
        ]
    }

    with open(
        RESULTS_DIR / "drift_results.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            summary,
            file,
            indent=4,
            allow_nan=False
        )

    generate_plots(
        comparison,
        reference_scores,
        normal_scores,
        drifted_scores
    )

    print("\nFEATURE DRIFT RESULTS")

    print(
        comparison[
            [
                "scenario",
                "feature",
                "psi",
                "ks_statistic",
                "status",
                "missing_rate_change_pp"
            ]
        ].round(4).to_string(index=False)
    )

    print("\nDRIFT MONITORING SUMMARY")

    print(json.dumps(summary, indent=4))


if __name__ == "__main__":
    main()

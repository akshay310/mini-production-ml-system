import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
    roc_auc_score,
    balanced_accuracy_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    precision_recall_curve,
    roc_curve
)

from src.config import PLOTS_DIR, MINIMUM_PRECISION


def calculate_metrics(y_true, probabilities, threshold=0.5):
    """Calculate classification and ranking metrics."""

    predictions = (
        probabilities >= threshold
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1]
    ).ravel()

    return {
        "threshold": float(threshold),
        "accuracy": float(
            accuracy_score(y_true, predictions)
        ),
        "balanced_accuracy": float(
            balanced_accuracy_score(y_true, predictions)
        ),
        "precision": float(
            precision_score(
                y_true, predictions, zero_division=0
            )
        ),
        "recall": float(
            recall_score(
                y_true, predictions, zero_division=0
            )
        ),
        "f1_score": float(
            f1_score(
                y_true, predictions, zero_division=0
            )
        ),
        "macro_f1": float(
            f1_score(
                y_true,
                predictions,
                average="macro",
                zero_division=0
            )
        ),
        "average_precision": float(
            average_precision_score(
                y_true, probabilities
            )
        ),
        "roc_auc": float(
            roc_auc_score(y_true, probabilities)
        ),
        "true_negatives": int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_positives": int(tp)
    }


def optimize_threshold(
    y_true,
    probabilities,
    minimum_precision=MINIMUM_PRECISION
):
    """
    Maximize recall while satisfying the
    minimum precision requirement.

    Threshold selection must use validation data.
    """

    precision, recall, thresholds = (
        precision_recall_curve(
            y_true,
            probabilities
        )
    )

    threshold_results = pd.DataFrame({
        "threshold": thresholds,
        "precision": precision[:-1],
        "recall": recall[:-1]
    })

    denominator = (
        threshold_results["precision"]
        + threshold_results["recall"]
    )

    threshold_results["f1_score"] = np.divide(
        2
        * threshold_results["precision"]
        * threshold_results["recall"],
        denominator,
        out=np.zeros(len(threshold_results)),
        where=denominator.to_numpy() > 0
    )

    eligible = threshold_results[
        threshold_results["precision"]
        >= minimum_precision
    ]

    if not eligible.empty:

        best = eligible.sort_values(
            ["recall", "f1_score", "precision"],
            ascending=False
        ).iloc[0]

        strategy = "maximum_recall_at_minimum_precision"

    else:

        best = threshold_results.sort_values(
            ["f1_score", "precision"],
            ascending=False
        ).iloc[0]

        strategy = "maximum_f1_fallback"

    return {
        "threshold": float(best["threshold"]),
        "validation_precision": float(best["precision"]),
        "validation_recall": float(best["recall"]),
        "validation_f1": float(best["f1_score"]),
        "minimum_precision_target": minimum_precision,
        "precision_target_met": bool(
            best["precision"] >= minimum_precision
        ),
        "strategy": strategy
    }, threshold_results


def plot_confusion_matrix(
    y_true,
    probabilities,
    threshold,
    model_name,
    filename
):

    predictions = (
        probabilities >= threshold
    ).astype(int)

    fig, ax = plt.subplots(figsize=(6, 5))

    ConfusionMatrixDisplay.from_predictions(
        y_true,
        predictions,
        labels=[0, 1],
        display_labels=["Retained", "Churned"],
        cmap="Blues",
        colorbar=False,
        ax=ax
    )

    ax.set_title(
        f"{model_name}\nThreshold = {threshold:.3f}"
    )

    fig.tight_layout()

    fig.savefig(
        PLOTS_DIR / filename,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)


def plot_precision_recall_curves(
    y_true,
    model_probabilities
):

    plt.figure(figsize=(8, 6))

    for model_name, probabilities in (
        model_probabilities.items()
    ):

        precision, recall, _ = (
            precision_recall_curve(
                y_true,
                probabilities
            )
        )

        ap = average_precision_score(
            y_true,
            probabilities
        )

        plt.plot(
            recall,
            precision,
            label=f"{model_name} (AP={ap:.3f})",
            linewidth=2
        )

    prevalence = np.mean(y_true)

    plt.axhline(
        prevalence,
        linestyle="--",
        color="gray",
        label=f"Class prevalence ({prevalence:.3f})"
    )

    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Test Precision-Recall Curve")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        PLOTS_DIR / "08_precision_recall_curve.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()


def plot_roc_curves(
    y_true,
    model_probabilities
):

    plt.figure(figsize=(8, 6))

    for model_name, probabilities in (
        model_probabilities.items()
    ):

        fpr, tpr, _ = roc_curve(
            y_true,
            probabilities
        )

        auc = roc_auc_score(
            y_true,
            probabilities
        )

        plt.plot(
            fpr,
            tpr,
            linewidth=2,
            label=f"{model_name} (AUC={auc:.3f})"
        )

    plt.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        color="gray"
    )

    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("Test ROC Curve")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        PLOTS_DIR / "09_roc_curve.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()


def plot_threshold_analysis(
    threshold_results,
    selected_threshold
):

    plt.figure(figsize=(9, 5))

    plt.plot(
        threshold_results["threshold"],
        threshold_results["precision"],
        label="Precision"
    )

    plt.plot(
        threshold_results["threshold"],
        threshold_results["recall"],
        label="Recall"
    )

    plt.plot(
        threshold_results["threshold"],
        threshold_results["f1_score"],
        label="F1-score"
    )

    plt.axvline(
        selected_threshold,
        linestyle="--",
        color="black",
        label=f"Selected threshold: {selected_threshold:.3f}"
    )

    plt.axhline(
        MINIMUM_PRECISION,
        linestyle=":",
        color="gray",
        label="Minimum precision target"
    )

    plt.xlabel("Classification Threshold")
    plt.ylabel("Metric Value")
    plt.title("Validation Threshold Optimization")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        PLOTS_DIR / "10_threshold_analysis.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()


def plot_model_comparison(results):

    comparison = pd.DataFrame(results).T

    metrics = [
        "accuracy",
        "precision",
        "recall",
        "macro_f1",
        "average_precision",
        "roc_auc"
    ]

    ax = comparison[metrics].plot(
        kind="bar",
        figsize=(12, 6),
        width=0.8
    )

    ax.set_title("Test Model Performance at Threshold 0.5")
    ax.set_ylabel("Metric Value")
    ax.set_xlabel("Model")
    ax.set_ylim(0, 1.1)

    plt.xticks(rotation=0)
    plt.legend(loc="upper center", ncol=3)
    plt.tight_layout()

    plt.savefig(
        PLOTS_DIR / "11_model_comparison.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

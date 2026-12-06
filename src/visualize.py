import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import auc, confusion_matrix, roc_curve

from src.data import load_dataset

ARTIFACTS_DIR = Path("artifacts")


def plot_confusion_matrix_panel(ax, cm: np.ndarray, classes: np.ndarray) -> None:
    """Draw a clean confusion matrix with raw counts and row recall percentages."""
    row_sums = np.maximum(cm.sum(axis=1, keepdims=True), 1)
    cm_pct = (cm / row_sums) * 100.0

    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    ax.set_title("1. Holdout Confusion Matrix (n = 543)", fontsize=11, fontweight="bold", pad=10)
    ticks = np.arange(len(classes))
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xticklabels(classes, fontsize=10)
    ax.set_yticklabels(classes, fontsize=10)
    ax.set_xlabel("Predicted Label", fontsize=10)
    ax.set_ylabel("Actual Label", fontsize=10)

    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            label = f"{cm[i, j]}\n({cm_pct[i, j]:.1f}%)"
            ax.text(
                j, i, label,
                ha="center", va="center",
                color="white" if cm[i, j] > thresh else "#111827",
                fontsize=11,
                fontweight="bold" if i == j else "normal",
            )
    return im


def main() -> None:
    model_path = ARTIFACTS_DIR / "sentiment_pipeline.joblib"
    metrics_path = ARTIFACTS_DIR / "metrics.json"

    if not model_path.exists() or not metrics_path.exists():
        raise FileNotFoundError("Run 'python -m src.train' first to generate model and metrics.")

    model = joblib.load(model_path)
    with open(metrics_path, "r", encoding="utf-8") as f:
        metrics = json.load(f)

    # Load the exact 543 unseen holdout tweets (0% ID overlap)
    _, val_df, _ = load_dataset(data_dir="data", binary_only=True)
    X_val = val_df["tweet"]
    y_val = val_df["label"]

    classes = model.classes_  # ['Negative', 'Positive']
    y_pred = model.predict(X_val)
    y_proba = model.predict_proba(X_val)

    pos_idx = int(np.where(classes == "Positive")[0][0])
    y_val_bin = (y_val == "Positive").astype(int)
    pos_scores = y_proba[:, pos_idx]

    cm = confusion_matrix(y_val, y_pred, labels=classes)
    fpr, tpr, _ = roc_curve(y_val_bin, pos_scores)
    roc_auc = auc(fpr, tpr)

    threshold = metrics["confidence_routing_metrics"]["confidence_threshold"]
    confidences = y_proba.max(axis=1)
    correct_mask = (y_pred == y_val).to_numpy()

    # --- Build 2x2 Evaluation Dashboard ---
    fig, axes = plt.subplots(2, 2, figsize=(13, 10), dpi=150)
    fig.patch.set_facecolor("white")

    # Panel 1: Confusion Matrix
    plot_confusion_matrix_panel(axes[0, 0], cm, classes)

    # Panel 2: ROC Curve
    ax_roc = axes[0, 1]
    ax_roc.plot(fpr, tpr, color="#2563eb", lw=2.5, label=f"Logistic Regression (AUC = {roc_auc:.4f})")
    ax_roc.fill_between(fpr, tpr, alpha=0.10, color="#2563eb")
    ax_roc.plot([0, 1], [0, 1], color="#9ca3af", lw=1.2, linestyle="--", label="Random Baseline (AUC = 0.50)")
    ax_roc.set_title("2. ROC Curve (Unseen Holdout Set)", fontsize=11, fontweight="bold", pad=10)
    ax_roc.set_xlabel("False Positive Rate", fontsize=10)
    ax_roc.set_ylabel("True Positive Rate", fontsize=10)
    ax_roc.legend(loc="lower right", frameon=True, fontsize=9.5)
    ax_roc.grid(alpha=0.25)

    # Panel 3: 3-Model CV Benchmark
    ax_bench = axes[1, 0]
    bench = metrics["cv_benchmark_5fold_group_safe"]
    model_names = list(bench.keys())
    cv_accs = [bench[m]["cv_accuracy"] * 100 for m in model_names]
    cv_f1s = [bench[m]["cv_f1_weighted"] * 100 for m in model_names]

    x = np.arange(len(model_names))
    width = 0.34
    bars1 = ax_bench.bar(x - width / 2, cv_accs, width, label="CV Accuracy (%)", color="#1d4ed8")
    bars2 = ax_bench.bar(x + width / 2, cv_f1s, width, label="CV Weighted F1 (%)", color="#10b981")

    for bars in (bars1, bars2):
        for bar in bars:
            h = bar.get_height()
            ax_bench.text(
                bar.get_x() + bar.get_width() / 2, h + 0.12,
                f"{h:.2f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold"
            )

    ax_bench.set_title("3. 5-Fold Group-Safe CV Benchmark", fontsize=11, fontweight="bold", pad=10)
    ax_bench.set_xticks(x)
    ax_bench.set_xticklabels(model_names, fontsize=9.5)
    ax_bench.set_ylim(76, 82.5)
    ax_bench.set_ylabel("Score (%)", fontsize=10)
    ax_bench.legend(loc="lower right", fontsize=9)
    ax_bench.grid(axis="y", alpha=0.25)

    # Panel 4: Confidence Distribution & 58% Routing Gate
    ax_conf = axes[1, 1]
    bins = np.linspace(0.5, 1.0, 21)
    ax_conf.hist(
        confidences[correct_mask], bins=bins, alpha=0.75,
        color="#10b981", edgecolor="white", label="Correct Predictions"
    )
    ax_conf.hist(
        confidences[~correct_mask], bins=bins, alpha=0.80,
        color="#ef4444", edgecolor="white", label="Incorrect Predictions"
    )
    ax_conf.axvline(
        threshold, color="#d97706", linestyle="--", lw=2.2,
        label=f"{int(threshold * 100)}% Gate -> Neutral (Needs Review)"
    )
    ax_conf.axvspan(0.5, threshold, color="#fef3c7", alpha=0.35)
    ax_conf.set_title("4. Confidence Gate & Error Separation", fontsize=11, fontweight="bold", pad=10)
    ax_conf.set_xlabel("Model Confidence Score", fontsize=10)
    ax_conf.set_ylabel("Number of Holdout Tweets", fontsize=10)
    ax_conf.legend(loc="upper left", fontsize=8.8)
    ax_conf.grid(axis="y", alpha=0.25)

    fig.suptitle(
        "Twitter Sentiment Pipeline — Leakage-Free Evaluation Dashboard",
        fontsize=14, fontweight="bold", y=0.98
    )
    plt.tight_layout(rect=[0, 0, 1, 0.95])

    dashboard_path = ARTIFACTS_DIR / "evaluation_dashboard.png"
    plt.savefig(dashboard_path, dpi=150)
    plt.close(fig)

    # Also refresh standalone confusion_matrix.png for clean single-chart use
    fig_cm, ax_cm = plt.subplots(figsize=(6.2, 5.2), dpi=150)
    im = plot_confusion_matrix_panel(ax_cm, cm, classes)
    fig_cm.colorbar(im, ax=ax_cm, label="Tweet Count")
    plt.tight_layout()
    plt.savefig(ARTIFACTS_DIR / "confusion_matrix.png", dpi=150)
    plt.close(fig_cm)

    print(f"Saved 4-panel dashboard -> {dashboard_path}")
    print(f"Refreshed standalone    -> {ARTIFACTS_DIR / 'confusion_matrix.png'}")


if __name__ == "__main__":
    main()
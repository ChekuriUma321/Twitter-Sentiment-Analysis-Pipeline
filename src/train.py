import json
import time
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold, cross_validate
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from src.data import load_dataset
from src.preprocessing import TextCleaner

ARTIFACTS_DIR = Path("artifacts")
CONFIDENCE_THRESHOLD = 0.58  # Below 58% -> routed to Neutral (needs_review)


def build_pipeline(classifier, min_df: int = 5, max_features: int = 50000) -> Pipeline:
    """Connect TextCleaner -> TF-IDF (unigrams + bigrams) -> Classifier."""
    return Pipeline([
        ("cleaner", TextCleaner()),
        ("tfidf", TfidfVectorizer(
            ngram_range=(1, 2),  
             token_pattern=r"(?u)\b\w+\b",     # Captures phrases like "not good", "do not"
            max_features=max_features,
            min_df=min_df,           # Filters rare ID-specific typos to prevent overfitting
            max_df=0.95,             # Ignores overly common words appearing in >95% of tweets
            sublinear_tf=True,       # Log-scales repeated spam words
        )),
        ("clf", classifier),
    ])


def measure_single_tweet_latency_ms(fitted_pipe: Pipeline, sample_texts: list[str]) -> float:
    """Measure realistic single-request API latency in milliseconds."""
    fitted_pipe.predict([sample_texts[0]])  # Warm-up call
    t0 = time.perf_counter()
    for text in sample_texts:
        fitted_pipe.predict([text])
    elapsed_ms = ((time.perf_counter() - t0) / len(sample_texts)) * 1000.0
    return round(elapsed_ms, 3)


def save_confusion_matrix(cm: np.ndarray, classes: np.ndarray, out_path: Path) -> None:
    """Save a clean confusion matrix showing both tweet counts and row percentages."""
    row_sums = np.maximum(cm.sum(axis=1, keepdims=True), 1)
    cm_pct = (cm / row_sums) * 100.0

    plt.figure(figsize=(6.2, 5.2))
    plt.imshow(cm, interpolation="nearest", cmap="Blues")
    plt.title("Leakage-Free Holdout Confusion Matrix", fontsize=13, pad=12)
    plt.colorbar(label="Tweet Count")

    ticks = np.arange(len(classes))
    plt.xticks(ticks, classes, fontsize=11)
    plt.yticks(ticks, classes, fontsize=11)

    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            cell_text = f"{cm[i, j]}\n({cm_pct[i, j]:.1f}%)"
            plt.text(
                j, i, cell_text,
                ha="center", va="center",
                color="white" if cm[i, j] > thresh else "black",
                fontsize=12,
                fontweight="bold" if i == j else "normal",
            )

    plt.ylabel("Actual Sentiment", fontsize=11)
    plt.xlabel("Predicted Sentiment", fontsize=11)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def main() -> None:
    start_time = time.time()
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load leakage-free binary data
    print("1/4 Loading leakage-free dataset...")
    train_df, val_df, audit_info = load_dataset(data_dir="data", binary_only=True)

    X_train = train_df["tweet"]
    y_train = train_df["label"]
    groups = train_df["id"]

    X_val = val_df["tweet"]
    y_val = val_df["label"]

    print(
        f"    Purged {audit_info['overlapping_ids_purged_from_train']} / "
        f"{audit_info['total_validation_ids']} leaked validation IDs from training."
    )
    print(f"    Train rows: {len(train_df):,} ({groups.nunique():,} unique IDs)")
    print(f"    Holdout validation rows: {len(val_df):,} (0% ID overlap)")

    # 2. Benchmark 3 models on Accuracy, F1, AND Latency
    print("\n2/4 Benchmarking 3 models (5-fold group-safe CV + single-tweet latency)...")
    cv_5fold = StratifiedGroupKFold(n_splits=5)
    latency_sample = X_train.iloc[:200].tolist()


    candidates = {
        "MultinomialNB": MultinomialNB(alpha=0.5),
        "LinearSVC": LinearSVC(C=0.5, class_weight="balanced", random_state=42),
        "LogisticRegression": LogisticRegression(
            C=2.0, class_weight="balanced", solver="lbfgs", max_iter=1000, random_state=42
        ),
    }

    benchmark_results = {}
    for model_name, clf in candidates.items():
        pipe = build_pipeline(clf, min_df=5, max_features=50000)
        scores = cross_validate(
            pipe,
            X_train,
            y_train,
            cv=cv_5fold,
            groups=groups,
            scoring=["accuracy", "f1_weighted", "f1_macro"],
            n_jobs=-1,
        )

        # Fit once on training split to benchmark single-tweet CPU inference speed
        speed_pipe = clone(pipe).fit(X_train, y_train)
        latency_ms = measure_single_tweet_latency_ms(speed_pipe, latency_sample)

        benchmark_results[model_name] = {
            "cv_accuracy": round(float(scores["test_accuracy"].mean()), 4),
            "cv_f1_weighted": round(float(scores["test_f1_weighted"].mean()), 4),
            "cv_f1_macro": round(float(scores["test_f1_macro"].mean()), 4),
            "avg_latency_ms": latency_ms,
        }
        print(
            f"    {model_name:20s} | CV Acc: {benchmark_results[model_name]['cv_accuracy']:.4f} "
            f"| CV F1: {benchmark_results[model_name]['cv_f1_weighted']:.4f} "
            f"| Latency: {latency_ms:.3f} ms/tweet"
        )

    # 3. Tune LogisticRegression with stronger regularization to prevent overfitting
    print("\n3/4 Tuning LogisticRegression hyperparameters (GridSearchCV)...")
    tune_pipe = build_pipeline(
        LogisticRegression(class_weight="balanced", solver="lbfgs", max_iter=1000, random_state=42)
    )
    param_grid = {
        "tfidf__min_df": [2, 3],
        "clf__C": [1.0, 2.0, 3.0],
    }

    grid = GridSearchCV(
        estimator=tune_pipe,
        param_grid=param_grid,
        cv=StratifiedGroupKFold(n_splits=3),
        scoring="f1_weighted",
        n_jobs=-1,
    )
    
    grid.fit(X_train, y_train, groups=groups)
    print(f"    Best settings: {grid.best_params_}")
    print(f"    Best 3-fold group-safe CV Weighted F1: {grid.best_score_:.4f}")

    # Clone before refitting on all clean training data
    final_model = clone(grid.best_estimator_)
    final_model.fit(X_train, y_train)

    # 4. Honest Holdout Evaluation on untouched twitter_validation.csv
    print("\n4/4 Evaluating on 100% unseen holdout set (twitter_validation.csv)...")
    y_pred = final_model.predict(X_val)
    y_proba = final_model.predict_proba(X_val)
    classes = final_model.classes_  # Alphabetical: ['Negative', 'Positive']

    pos_idx = int(np.where(classes == "Positive")[0][0])
    y_val_bin = (y_val == "Positive").astype(int)

    holdout_metrics = {
        "accuracy": round(float(accuracy_score(y_val, y_pred)), 4),
        "precision_weighted": round(float(precision_score(y_val, y_pred, average="weighted")), 4),
        "recall_weighted": round(float(recall_score(y_val, y_pred, average="weighted")), 4),
        "f1_weighted": round(float(f1_score(y_val, y_pred, average="weighted")), 4),
        "f1_macro": round(float(f1_score(y_val, y_pred, average="macro")), 4),
        "roc_auc": round(float(roc_auc_score(y_val_bin, y_proba[:, pos_idx])), 4),
    }

    # Check how well our 65% confidence routing separates confident vs borderline tweets
    confidences = y_proba.max(axis=1)
    confident_mask = confidences >= CONFIDENCE_THRESHOLD
    confident_coverage = round(float(confident_mask.mean()), 4)
    confident_accuracy = (
        round(float(accuracy_score(y_val[confident_mask], y_pred[confident_mask])), 4)
        if confident_mask.any()
        else 0.0
    )

    routing_metrics = {
        "confidence_threshold": CONFIDENCE_THRESHOLD,
        "confident_coverage": confident_coverage,
        "confident_accuracy": confident_accuracy,
        "routed_to_neutral_review_pct": round(float(1.0 - confident_coverage), 4),
    }

    print("\nClassification Report (100% Unseen Holdout):")
    print(classification_report(y_val, y_pred, digits=4))

    cm = confusion_matrix(y_val, y_pred, labels=classes)
    print(f"Confusion Matrix (Classes: {classes.tolist()}):")
    print(cm)

    # Save error analysis CSV for inspecting mistakes (sarcasm, slang, etc.)
    errors_df = pd.DataFrame({
        "id": val_df["id"],
        "actual": y_val,
        "predicted": y_pred,
        "confidence": np.round(confidences, 4),
        "tweet": X_val,
    })
    errors_df = errors_df[errors_df["actual"] != errors_df["predicted"]].sort_values(
        by="confidence", ascending=False
    )
    errors_path = ARTIFACTS_DIR / "misclassified_samples.csv"
    errors_df.to_csv(errors_path, index=False)

    # Save chart, model artifact, and JSON metrics report
    cm_path = ARTIFACTS_DIR / "confusion_matrix.png"
    model_path = ARTIFACTS_DIR / "sentiment_pipeline.joblib"
    metrics_path = ARTIFACTS_DIR / "metrics.json"

    save_confusion_matrix(cm, classes, cm_path)
    joblib.dump(final_model, model_path)
    model_size_mb = round(model_path.stat().st_size / (1024 * 1024), 2)
    final_latency_ms = measure_single_tweet_latency_ms(final_model, latency_sample)

    elapsed = round(time.time() - start_time, 2)
    report = {
        "data_leakage_audit": audit_info,
        "train_rows": int(len(train_df)),
        "unique_train_tweet_ids": int(groups.nunique()),
        "holdout_rows": int(len(val_df)),
        "trained_classes": classes.tolist(),
        "inference_output_labels": ["Positive", "Negative", f"Neutral (confidence < {CONFIDENCE_THRESHOLD})"],
        "cv_benchmark_5fold_group_safe": benchmark_results,
        "best_params": grid.best_params_,
        "holdout_metrics": holdout_metrics,
        "confidence_routing_metrics": routing_metrics,
        "production_profile": {
            "model_size_mb": model_size_mb,
            "avg_single_tweet_latency_ms": final_latency_ms,
            "training_seconds": elapsed,
        },
    }
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(f"\n--- Training Complete in {elapsed}s (Model size: {model_size_mb} MB, Latency: {final_latency_ms} ms/tweet) ---")
    print(f"Honest Holdout Accuracy (all {len(val_df)} tweets) : {holdout_metrics['accuracy'] * 100:.2f}%")
    print(f"Honest Holdout Weighted F1                 : {holdout_metrics['f1_weighted']:.4f}")
    print(f"Honest Holdout ROC-AUC                     : {holdout_metrics['roc_auc']:.4f}")
    print(
        f"Confidence Gate (>= {int(CONFIDENCE_THRESHOLD * 100)}%): "
        f"{confident_coverage * 100:.1f}% auto-classified at {confident_accuracy * 100:.2f}% accuracy | "
        f"{(1.0 - confident_coverage) * 100:.1f}% routed to Neutral (needs_review)"
    )
    print(f"Saved model   -> {model_path}")
    print(f"Saved metrics -> {metrics_path}")
    print(f"Saved errors  -> {errors_path}")
    print(f"Saved chart   -> {cm_path}")


if __name__ == "__main__":
    main()
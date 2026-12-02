"""Calculate PR-AUC, F1-macro, recall-at-precision, cost, and confusion metrics."""

import json
from pathlib import Path
import joblib
import numpy as np
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
)
from tqdm import tqdm

from src.data_pipeline import NUMERIC_COLS, TARGET_COL, load_and_split_temporal


def recall_at_precision(
    y_true: np.ndarray[tuple[int, ...], np.dtype[np.int_]],
    y_proba: np.ndarray[tuple[int, ...], np.dtype[np.float64]],
    target_precision: float = 0.30,
) -> float:
    """Return the highest recall attained at or above the requested precision.

    Args:
        y_true: Binary ground-truth labels.
        y_proba: Predicted fraud probabilities.
        target_precision: Minimum precision constraint.

    Returns:
        Maximum recall meeting the precision constraint, or zero if none does.
    """
    precisions, recalls, _ = precision_recall_curve(y_true, y_proba)
    valid = np.where(precisions[:-1] >= target_precision)[0]
    if len(valid) == 0:
        return 0.0
    return float(np.max(recalls[valid]))


def expected_loss(
    y_true: np.ndarray[tuple[int, ...], np.dtype[np.int_]],
    y_pred: np.ndarray[tuple[int, ...], np.dtype[np.int_]],
    fn_cost: float = 250.0,
    fp_cost: float = 5.0,
) -> float:
    """Calculate total false-negative and false-positive costs.

    Args:
        y_true: Binary ground-truth labels.
        y_pred: Binary predicted labels.
        fn_cost: Cost assigned to each missed fraud.
        fp_cost: Cost assigned to each legitimate transaction flagged.

    Returns:
        Total estimated misclassification cost.
    """
    _, fp, fn, _ = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return float(fn * fn_cost + fp * fp_cost)


def evaluate_test(
    data_path: str = "data/creditcard.csv",
    artifacts_dir: str = "artifacts",
) -> dict[str, dict[str, float | dict[str, int]]]:
    """Evaluate saved models on the held-out chronological test split.

    Args:
        data_path: CSV used to recreate the temporal test split.
        artifacts_dir: Directory containing trained models and threshold metadata.

    Returns:
        Metrics for each model, including its confusion-matrix counts.
    """
    art_dir = Path(artifacts_dir)
    with tqdm(total=1, desc="Loading test data", unit="step") as progress:
        _, _, test_df = load_and_split_temporal(data_path)
        progress.update()

    X_test = test_df[NUMERIC_COLS]
    y_test = test_df[TARGET_COL].to_numpy(dtype=int)

    meta = json.loads((art_dir / "threshold.json").read_text())
    threshold = float(meta["optimal_threshold"])

    baseline = joblib.load(art_dir / "baseline.joblib")
    model = joblib.load(art_dir / "model.joblib")

    results = {}
    models = [
        ("LogisticRegression_Baseline", baseline, 0.50),
        ("LightGBM_Tuned", model, threshold),
    ]
    for name, pipe, thresh in tqdm(models, desc="Evaluating models", unit="model"):
        proba = pipe.predict_proba(X_test)[:, 1]
        preds = (proba >= thresh).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_test, preds, labels=[0, 1]).ravel()

        metrics = {
            "threshold": thresh,
            "pr_auc": round(float(average_precision_score(y_test, proba)), 4),
            "f1_macro": round(float(f1_score(y_test, preds, average="macro", zero_division=0)), 4),
            "fraud_f1": round(float(f1_score(y_test, preds, pos_label=1, zero_division=0)), 4),
            "fraud_precision": round(float(precision_score(y_test, preds, pos_label=1, zero_division=0)), 4),
            "fraud_recall": round(float(recall_score(y_test, preds, pos_label=1, zero_division=0)), 4),
            "recall_at_p30": round(recall_at_precision(y_test, proba, 0.30), 4),
            "expected_cost_usd": round(expected_loss(y_test, preds), 2),
            "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        }
        results[name] = metrics

    print("\n=== Held-Out Temporal Test Evaluation (creditcard.csv) ===")
    for model_name, m in results.items():
        cm = m["confusion_matrix"]
        print(
            f"\n[{model_name}] (thresh={m['threshold']})\n"
            f"  PR-AUC: {m['pr_auc']} | F1-Macro: {m['f1_macro']} | Fraud F1: {m['fraud_f1']}\n"
            f"  Precision: {m['fraud_precision']} | Recall: {m['fraud_recall']} | Recall@P>=0.30: {m['recall_at_p30']}\n"
            f"  Expected Cost ($250 FN / $5 FP): ${m['expected_cost_usd']:,.2f}\n"
            f"  CM -> TP={cm['tp']}, FP={cm['fp']}, FN={cm['fn']}, TN={cm['tn']}"
        )

    return results


if __name__ == "__main__":
    evaluate_test()
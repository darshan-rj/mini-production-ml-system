"""Train baseline and LightGBM models and export serving artifacts."""

import json
from pathlib import Path
import joblib
import lightgbm as lgb
from lightgbm.callback import CallbackEnv
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score
from sklearn.pipeline import Pipeline
from tqdm import tqdm

from src.data_pipeline import (
    NUMERIC_COLS,
    TARGET_COL,
    build_preprocessor,
    load_and_split_temporal,
)


def tune_threshold(
    y_true: np.ndarray[tuple[int, ...], np.dtype[np.int_]],
    y_proba: np.ndarray[tuple[int, ...], np.dtype[np.float64]],
    min_precision: float = 0.30,
) -> float:
    """Choose the validation threshold with the best F1 at required precision.

    Args:
        y_true: Binary ground-truth labels.
        y_proba: Predicted fraud probabilities for those labels.
        min_precision: Minimum fraud precision accepted during selection.

    Returns:
        The selected probability threshold, or the best-F1 fallback threshold.
    """
    thresholds = np.linspace(0.05, 0.95, 181)
    best_t = 0.50
    best_f1 = -1.0

    for t in thresholds:
        preds = (y_proba >= t).astype(int)
        if preds.sum() == 0:
            continue
        p = precision_score(y_true, preds, zero_division=0)
        r = recall_score(y_true, preds, zero_division=0)
        if p >= min_precision and (p + r) > 0:
            f1 = 2 * p * r / (p + r)
            if f1 > best_f1:
                best_f1 = f1
                best_t = float(t)

    if best_f1 < 0:
        for t in thresholds:
            preds = (y_proba >= t).astype(int)
            f1 = f1_score(y_true, preds, pos_label=1, zero_division=0)
            if f1 > best_f1:
                best_f1 = f1
                best_t = float(t)

    return round(best_t, 4)


def compute_reference_stats(
    train_df: pd.DataFrame,
) -> dict[str, dict[str, dict[str, list[float]]]]:
    """Build training distributions used as the drift-monitoring reference.

    Args:
        train_df: Feature-engineered training transactions.

    Returns:
        Numeric feature bin edges, expected proportions, and reference samples.
    """
    stats = {"numeric": {}, "categorical": {}}
    monitored_cols = ["Time", "Amount", "log_amount", "hour_of_day", "V1", "V2", "V3", "V4", "V14", "V17"]

    for col in monitored_cols:
        s = train_df[col].dropna().to_numpy(dtype=float)
        edges = np.unique(np.quantile(s, np.linspace(0, 1, 11)))
        if len(edges) < 2:
            edges = np.array([s.min() - 1.0, s.max() + 1.0])
        counts, _ = np.histogram(s, bins=edges)
        proportions = np.maximum(counts / max(len(s), 1), 1e-6)
        stats["numeric"][col] = {
            "bin_edges": edges.tolist(),
            "expected_proportions": proportions.tolist(),
            "sample": s[:2000].tolist(),
        }

    return stats


def train_models(data_path: str = "data/creditcard.csv", artifacts_dir: str = "artifacts") -> None:
    """Fit baseline and LightGBM classifiers and write model metadata.

    Args:
        data_path: CSV used for the chronological train/validation/test split.
        artifacts_dir: Directory receiving serialized models and JSON metadata.
    """
    out_dir = Path(artifacts_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    with tqdm(total=1, desc="Loading and splitting data", unit="step") as progress:
        train_df, val_df, _ = load_and_split_temporal(data_path)
        progress.update()
    X_train, y_train = train_df[NUMERIC_COLS], train_df[TARGET_COL].to_numpy(dtype=int)
    X_val, y_val = val_df[NUMERIC_COLS], val_df[TARGET_COL].to_numpy(dtype=int)

    n_pos = max(int((y_train == 1).sum()), 1)
    n_neg = int((y_train == 0).sum())
    scale_pos_weight = round(n_neg / n_pos, 2)

    baseline_pipe = Pipeline(
        steps=[
            ("prep", build_preprocessor()),
            ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)),
        ]
    )
    with tqdm(total=1, desc="Fitting baseline model", unit="step") as progress:
        baseline_pipe.fit(X_train, y_train)
        progress.update()
    base_pr_auc = average_precision_score(y_val, baseline_pipe.predict_proba(X_val)[:, 1])

    lgbm_clf = lgb.LGBMClassifier(
        n_estimators=500,
        learning_rate=0.04,
        num_leaves=31,
        scale_pos_weight=scale_pos_weight,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        min_child_samples=30,
        n_jobs=1,
        random_state=42,
        verbose=-1,
    )
    model_pipe = Pipeline(
        steps=[
            ("prep", build_preprocessor()),
            ("clf", lgbm_clf),
        ]
    )
    with tqdm(total=lgbm_clf.n_estimators, desc="Training LightGBM", unit="round") as progress:
        def update_training_progress(env: CallbackEnv) -> None:
            completed_rounds = env.iteration + 1
            progress.update(completed_rounds - int(progress.n))

        model_pipe.fit(X_train, y_train, clf__callbacks=[update_training_progress])
    val_proba = model_pipe.predict_proba(X_val)[:, 1]
    lgb_pr_auc = average_precision_score(y_val, val_proba)
    opt_threshold = tune_threshold(y_val, val_proba, min_precision=0.30)

    with tqdm(total=1, desc="Saving model artifacts", unit="step") as progress:
        joblib.dump(baseline_pipe, out_dir / "baseline.joblib", compress=3)
        joblib.dump(model_pipe, out_dir / "model.joblib", compress=3)

        meta = {
            "optimal_threshold": opt_threshold,
            "scale_pos_weight": scale_pos_weight,
            "val_baseline_pr_auc": round(float(base_pr_auc), 4),
            "val_lgbm_pr_auc": round(float(lgb_pr_auc), 4),
            "feature_cols": NUMERIC_COLS,
        }
        (out_dir / "threshold.json").write_text(json.dumps(meta, indent=2))
        (out_dir / "ref_stats.json").write_text(json.dumps(compute_reference_stats(train_df)))
        progress.update()

    print(f"Training complete | scale_pos_weight={scale_pos_weight}")
    print(f"Val PR-AUC -> Baseline (LogReg): {base_pr_auc:.4f} | LightGBM: {lgb_pr_auc:.4f}")
    print(f"Tuned Decision Threshold (Val): {opt_threshold:.4f}")


if __name__ == "__main__":
    train_models()
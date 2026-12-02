"""Ingestion, cleaning, and leak-free temporal/stratified splitting."""

from typing import Tuple
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler

PCA_COLS: list[str] = [f"V{i}" for i in range(1, 29)]
RAW_NUMERIC_COLS: list[str] = ["Time", "Amount"]
DERIVED_NUMERIC_COLS: list[str] = ["log_amount", "hour_of_day", "is_night"]
NUMERIC_COLS: list[str] = RAW_NUMERIC_COLS + PCA_COLS + DERIVED_NUMERIC_COLS
CATEGORICAL_COLS: list[str] = []

TARGET_COL = "Class"
TIME_COL = "Time"


def add_domain_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of the input with deterministic transaction features.

    Args:
        df: Transactions containing ``Time`` and ``Amount`` columns.

    Returns:
        A copy with ``log_amount``, ``hour_of_day``, and ``is_night`` added.
    """
    out = df.copy()
    amount_val = out["Amount"].astype(float)
    time_val = out["Time"].astype(float)

    out["log_amount"] = np.log1p(np.clip(amount_val, 0.0, None))
    hour = ((time_val // 3600) % 24).astype(int)
    out["hour_of_day"] = hour
    out["is_night"] = ((hour >= 0) & (hour <= 5)).astype(int)
    return out


def get_model_feature_lists() -> Tuple[list[str], list[str]]:
    """Return the numeric and categorical feature names used by the model."""
    return NUMERIC_COLS, CATEGORICAL_COLS


def load_and_split_temporal(
    csv_path: str = "data/creditcard.csv",
    train_frac: float = 0.70,
    val_frac: float = 0.15,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load, sort, engineer features, and split transactions chronologically.

    Args:
        csv_path: Input CSV containing transaction features and the target.
        train_frac: Fraction of rows assigned to the training split.
        val_frac: Fraction of rows assigned to validation after training.

    Returns:
        Training, validation, and test frames in chronological order.
    """
    df = pd.read_csv(csv_path)
    df = df.sort_values(TIME_COL, kind="mergesort").reset_index(drop=True)
    df = add_domain_features(df)

    n = len(df)
    train_end = int(n * train_frac)
    val_end = int(n * (train_frac + val_frac))

    train_df = df.iloc[:train_end].copy()
    val_df = df.iloc[train_end:val_end].copy()
    test_df = df.iloc[val_end:].copy()

    assert train_df[TIME_COL].max() <= val_df[TIME_COL].min(), "Temporal leakage between train and val!"
    assert val_df[TIME_COL].max() <= test_df[TIME_COL].min(), "Temporal leakage between val and test!"

    return train_df, val_df, test_df


def build_preprocessor() -> ColumnTransformer:
    """Create median-imputation and robust-scaling preprocessing for numeric features.

    Fit this transformer on the training fold only to avoid data leakage.
    """
    numeric_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", RobustScaler()),
        ]
    )

    return ColumnTransformer(
        transformers=[("num", numeric_pipe, NUMERIC_COLS)],
        remainder="drop",
    )
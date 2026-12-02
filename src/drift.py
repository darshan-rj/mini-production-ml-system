"""Calculate PSI and KS-test drift statistics for monitoring."""

import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from tqdm import tqdm

from src.data_pipeline import add_domain_features


def compute_psi(expected_props: list[float], actual_props: list[float]) -> float:
    """Calculate the Population Stability Index for corresponding histogram bins.

    Args:
        expected_props: Reference proportions for each bin.
        actual_props: Current proportions for the same bins.

    Returns:
        PSI value, where larger values indicate greater distribution shift.
    """
    exp = np.clip(np.asarray(expected_props, dtype=float), 1e-6, 1.0)
    act = np.clip(np.asarray(actual_props, dtype=float), 1e-6, 1.0)
    exp = exp / exp.sum()
    act = act / act.sum()
    return float(np.sum((act - exp) * np.log(act / exp)))


def detect_drift(
    current_df: pd.DataFrame,
    ref_stats_path: str = "artifacts/ref_stats.json",
    psi_warn: float = 0.10,
    psi_alert: float = 0.25,
    ks_p_threshold: float = 0.01,
) -> dict[str, dict[str, dict[str, float | str]] | list[str]]:
    """Compare current numeric features with the saved reference distributions.

    Args:
        current_df: Transactions to check for distribution changes.
        ref_stats_path: JSON reference statistics produced during training.
        psi_warn: PSI threshold for reporting a minor shift.
        psi_alert: PSI threshold for reporting a drift alert.
        ks_p_threshold: KS-test p-value threshold for reporting a drift alert.

    Returns:
        Per-feature PSI and KS results, plus a list of drift alerts.
    """
    ref = json.loads(Path(ref_stats_path).read_text())
    df = add_domain_features(current_df)

    report = {"numeric": {}, "categorical": {}, "alerts": []}

    numeric_stats = ref.get("numeric", {})
    for col, info in tqdm(
        numeric_stats.items(),
        total=len(numeric_stats),
        desc="Checking feature drift",
        unit="feature",
    ):
        if col not in df.columns:
            continue
        cur_vals = df[col].dropna().to_numpy(dtype=float)
        if len(cur_vals) == 0:
            continue

        edges = np.asarray(info["bin_edges"], dtype=float)
        counts, _ = np.histogram(cur_vals, bins=edges)
        act_props = counts / max(len(cur_vals), 1)
        psi = compute_psi(info["expected_proportions"], act_props.tolist())

        ref_sample = np.asarray(info["sample"], dtype=float)
        ks_stat, ks_pval = ks_2samp(ref_sample, cur_vals)

        status = "OK"
        if psi >= psi_alert or ks_pval < ks_p_threshold:
            status = "DRIFT_ALERT"
            report["alerts"].append(f"{col}: PSI={psi:.4f}, KS_p={ks_pval:.2e}")
        elif psi >= psi_warn:
            status = "MINOR_SHIFT"

        report["numeric"][col] = {
            "psi": round(psi, 4),
            "ks_stat": round(float(ks_stat), 4),
            "ks_pvalue": float(ks_pval),
            "status": status,
        }

    return report
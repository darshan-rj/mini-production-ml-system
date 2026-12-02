"""Unit and integration tests for schemas, leakage, inference, and fallback."""
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from data.generate_transactions import generate_transactions
from serving.app import app
from src.data_pipeline import load_and_split_temporal
from src.drift import detect_drift


@pytest.fixture(scope="session")
def synthetic_transactions_csv(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Create a temporary synthetic dataset shared by data-pipeline tests."""
    output_path = tmp_path_factory.mktemp("fraud-data") / "creditcard.csv"
    generate_transactions(rows=5_000, fraud_rate=0.005, seed=42).to_csv(
        output_path,
        index=False,
    )
    return output_path


def _valid_payload(txn_id: str = "TXN_TEST_001") -> dict[str, str | float]:
    """Build a valid transaction payload for API tests."""
    return {
        "transaction_id": txn_id,
        "Time": 50000.0,
        "Amount": 85.0,
        **{f"V{i}": 0.1 for i in range(1, 29)},
    }


def test_synthetic_generator_is_reproducible() -> None:
    """Generate stable feature rows and keep the fraud prevalence below one percent."""
    first = generate_transactions(rows=1_000, fraud_rate=0.005, seed=17)
    second = generate_transactions(rows=1_000, fraud_rate=0.005, seed=17)

    assert first.equals(second)
    assert first["Class"].mean() < 0.01
    assert {"Time", "Amount", "Class", *(f"V{i}" for i in range(1, 29))} == set(first.columns)


def test_synthetic_generator_rejects_unrepresentable_prevalence() -> None:
    """Reject configurations that cannot keep positive fraud prevalence below one percent."""
    with pytest.raises(ValueError, match="at least 101"):
        generate_transactions(rows=100)


def test_temporal_split_no_leakage(synthetic_transactions_csv: Path) -> None:
    """Verify chronological data splits do not leak later transactions."""
    train_df, val_df, test_df = load_and_split_temporal(str(synthetic_transactions_csv))
    assert len(train_df) > len(val_df) > 0
    assert train_df["Time"].max() <= val_df["Time"].min()
    assert val_df["Time"].max() <= test_df["Time"].min()


def test_schema_validation_rejects_malformed_payload() -> None:
    """Reject transaction requests that violate the Pydantic schema."""
    with TestClient(app) as client:
        bad = _valid_payload("TXN_BAD")
        bad["Amount"] = -25.0
        res = client.post("/predict", json=bad)
        assert res.status_code == 422
        assert res.json()["error"] == "INVALID_SCHEMA_PAYLOAD"


def test_prediction_and_fallback() -> None:
    """Exercise successful prediction and the simulated fallback path."""
    with TestClient(app) as client:
        res_ok = client.post("/predict", json=_valid_payload("TXN_OK"))
        assert res_ok.status_code == 200
        body_ok = res_ok.json()
        assert 0.0 <= body_ok["fraud_probability"] <= 1.0
        assert body_ok["is_fraud_pred"] in (0, 1)

        res_fb = client.post(
            "/predict",
            json=_valid_payload("TXN_FB"),
            headers={"x-simulate-failure": "true"},
        )
        assert res_fb.status_code == 200
        body_fb = res_fb.json()
        assert body_fb["fallback_used"] is True
        assert body_fb["model_version"] == "fallback_rules_v1"


def test_drift_detection_runs(synthetic_transactions_csv: Path) -> None:
    """Check drift detection returns statistics for monitored features."""
    sample_df = pd.read_csv(synthetic_transactions_csv).tail(2000)
    report = detect_drift(sample_df)
    assert "Amount" in report["numeric"]
    assert "V14" in report["numeric"]
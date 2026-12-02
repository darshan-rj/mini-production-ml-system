"""FastAPI service with health, prediction, and fallback behavior."""

import argparse
import json
import logging
import os
import time
from collections.abc import AsyncGenerator, Mapping
from contextlib import asynccontextmanager
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from sklearn.pipeline import Pipeline
from tqdm import tqdm

from serving.schemas import CreditCardTransactionPayload, PredictionResponse
from src.data_pipeline import NUMERIC_COLS, add_domain_features

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger: logging.Logger = logging.getLogger("fraud_inference")


def deterministic_rule_fallback(
    record: Mapping[str, float | int | str | None],
) -> tuple[float, int, str]:
    """Estimate fraud risk from a small set of transaction rules.

    Args:
        record: Transaction fields used by the fallback rules.

    Returns:
        Fraud probability, binary prediction, and recommended decision.
    """
    amount = float(record.get("Amount", 0.0) or 0.0)
    v4 = float(record.get("V4", 0.0) or 0.0)
    v12 = float(record.get("V12", 0.0) or 0.0)
    v14 = float(record.get("V14", 0.0) or 0.0)

    risk_score = 0.02
    if amount >= 1000.0:
        risk_score += 0.20
    if v4 >= 3.0:
        risk_score += 0.20
    if v12 <= -3.0:
        risk_score += 0.25
    if v14 <= -3.0:
        risk_score += 0.30

    prob = round(min(max(risk_score, 0.01), 0.99), 4)
    pred = 1 if prob >= 0.50 else 0
    decision = "REVIEW_OR_BLOCK" if pred == 1 else "APPROVE"
    return prob, pred, decision


class FraudScorer:
    """Load fraud-model artifacts and score transactions with a rule fallback."""

    def __init__(self, artifacts_dir: str = "artifacts") -> None:
        """Initialize the scorer with an artifact directory and unloaded model."""
        self.artifacts_dir = Path(artifacts_dir)
        self.model: Pipeline | None = None
        self.threshold: float = 0.50
        self.feature_cols: list[str] = NUMERIC_COLS
        self.loaded: bool = False

    def load(self) -> None:
        """Load the serialized model and optional tuned decision threshold.

        Raises:
            FileNotFoundError: If the model artifact is missing.
        """
        model_path = self.artifacts_dir / "model.joblib"
        meta_path = self.artifacts_dir / "threshold.json"
        if not model_path.exists():
            raise FileNotFoundError(f"Missing model artifact at {model_path}")

        self.model = joblib.load(model_path)
        self.feature_cols = NUMERIC_COLS

        if meta_path.exists():
            meta = json.loads(meta_path.read_text())
            self.threshold = float(meta.get("optimal_threshold", 0.50))
        self.loaded = True
        logger.info("Loaded LightGBM pipeline (threshold=%.4f)", self.threshold)

    def score_dataframe(
        self,
        df: pd.DataFrame,
        force_fallback: bool = False,
    ) -> tuple[
        np.ndarray[tuple[int, ...], np.dtype[np.float64]],
        np.ndarray[tuple[int, ...], np.dtype[np.int_]],
        bool,
    ]:
        """Score a transaction frame with the model or deterministic fallback.

        Args:
            df: Transactions containing all required model features.
            force_fallback: Whether to bypass the model and use fallback rules.

        Returns:
            Fraud probabilities, binary predictions, and fallback-use status.
        """
        force_env = os.getenv("FORCE_FALLBACK", "0").strip() in {"1", "true", "yes"}
        latency_budget_ms = float(os.getenv("LATENCY_BUDGET_MS", "250.0"))
        start = time.perf_counter()

        if force_fallback or force_env or not self.loaded or self.model is None:
            probs, preds = [], []
            for row in df.to_dict(orient="records"):
                p, y, _ = deterministic_rule_fallback(row)
                probs.append(p)
                preds.append(y)
            return np.asarray(probs, dtype=float), np.asarray(preds, dtype=int), True

        try:
            feat_df = add_domain_features(df)[self.feature_cols]
            probs = self.model.predict_proba(feat_df)[:, 1]
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            if elapsed_ms > latency_budget_ms:
                logger.warning("Scoring took %.2f ms (> %.2f ms budget); triggering fallback", elapsed_ms, latency_budget_ms)
                return self.score_dataframe(df, force_fallback=True)
            preds = (probs >= self.threshold).astype(int)
            return probs, preds, False
        except Exception as exc:
            logger.error("Primary model scoring failed (%s); falling back to rule engine", exc)
            return self.score_dataframe(df, force_fallback=True)


scorer: FraudScorer = FraudScorer(os.getenv("ARTIFACTS_DIR", "artifacts"))


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """Load model artifacts when the FastAPI application starts."""
    try:
        scorer.load()
    except Exception as exc:
        logger.warning("Model not loaded at startup (%s); service will use fallback", exc)
    yield


app: FastAPI = FastAPI(
    title="Real-Time Fraud Detection API",
    version="1.0.0",
    lifespan=lifespan,
)


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(
    request: Request,
    exc: RequestValidationError,
) -> JSONResponse:
    """Return a consistent error response for invalid request payloads."""
    logger.warning("Payload schema validation failed on %s: %s", request.url.path, exc.errors())
    return JSONResponse(
        status_code=422,
        content={
            "error": "INVALID_SCHEMA_PAYLOAD",
            "detail": exc.errors(),
        },
    )


@app.get("/health")
def health() -> dict[str, str | bool | float]:
    """Report service status, model availability, and fallback configuration."""
    return {
        "status": "ok",
        "model_loaded": scorer.loaded,
        "threshold": scorer.threshold,
        "force_fallback": os.getenv("FORCE_FALLBACK", "0"),
    }


@app.post("/predict", response_model=PredictionResponse)
def predict(payload: CreditCardTransactionPayload, request: Request) -> PredictionResponse:
    """Validate and score one transaction, optionally simulating model failure."""
    t0 = time.perf_counter()
    sim_fail = request.headers.get("x-simulate-failure", "").lower() == "true"
    row_dict = payload.model_dump()
    txn_id = row_dict.get("transaction_id") or "TXN_LIVE"
    df = pd.DataFrame([row_dict])

    probs, preds, fallback_used = scorer.score_dataframe(df, force_fallback=sim_fail)
    prob = float(np.clip(probs[0], 0.0, 1.0))
    pred = int(preds[0])
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    decision = "REVIEW_OR_BLOCK" if pred == 1 else "APPROVE"

    logger.info(
        "txn_id=%s prob=%.4f pred=%d fallback=%s latency_ms=%.3f",
        txn_id,
        prob,
        pred,
        fallback_used,
        latency_ms,
    )

    return PredictionResponse(
        transaction_id=txn_id,
        fraud_probability=round(prob, 6),
        is_fraud_pred=pred,
        decision=decision,
        threshold_used=0.50 if fallback_used else scorer.threshold,
        model_version="fallback_rules_v1" if fallback_used else "lgbm_v1",
        fallback_used=fallback_used,
        latency_ms=latency_ms,
    )


def run_batch_cli(input_csv: str, output_csv: str, artifacts_dir: str = "artifacts", chunk_size: int = 10_000) -> None:
    """Score an input CSV in chunks and write transaction predictions.

    Args:
        input_csv: CSV containing transaction features.
        output_csv: Destination CSV for probabilities and fraud decisions.
        artifacts_dir: Directory containing the serialized model and threshold.
        chunk_size: Number of input rows processed per chunk.
    """
    batch_scorer = FraudScorer(artifacts_dir)
    batch_scorer.load()

    in_path = Path(input_csv)
    out_path = Path(output_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists():
        out_path.unlink()

    t_start = time.perf_counter()
    total_rows = 0
    fraud_flagged = 0

    logger.info("Batch scoring started | input=%s output=%s chunk_size=%d", in_path, out_path, chunk_size)
    chunks = pd.read_csv(in_path, chunksize=chunk_size)
    for chunk_idx, chunk in enumerate(tqdm(chunks, desc="Batch predictions", unit="chunk")):
        probs, preds, fallback_used = batch_scorer.score_dataframe(chunk)
        txn_ids = (
            chunk["transaction_id"].astype(str)
            if "transaction_id" in chunk.columns
            else pd.Series([f"CC_{idx}" for idx in chunk.index], index=chunk.index)
        )
        out_df = pd.DataFrame({
            "transaction_id": txn_ids,
            "fraud_probability": np.round(probs, 6),
            "is_fraud_pred": preds,
            "decision": np.where(preds == 1, "REVIEW_OR_BLOCK", "APPROVE"),
            "fallback_used": fallback_used,
        })
        out_df.to_csv(out_path, mode="a", header=(chunk_idx == 0), index=False)
        total_rows += len(out_df)
        fraud_flagged += int(preds.sum())

    elapsed_s = max(time.perf_counter() - t_start, 1e-6)
    throughput = total_rows / elapsed_s
    logger.info(
        "Batch scoring completed | rows=%d flagged=%d elapsed=%.2fs throughput=%.1f rec/sec",
        total_rows,
        fraud_flagged,
        elapsed_s,
        throughput,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Batch Fraud Scoring CLI")
    parser.add_argument("--input", required=True, help="Path to input transactions CSV")
    parser.add_argument("--output", required=True, help="Path to output predictions CSV")
    parser.add_argument("--artifacts-dir", default="artifacts", help="Directory containing serialized artifacts")
    parser.add_argument("--chunk-size", type=int, default=10_000, help="Vectorized chunk size")
    args = parser.parse_args()
    run_batch_cli(args.input, args.output, args.artifacts_dir, args.chunk_size)
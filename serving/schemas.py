"""Pydantic v2 request and response schemas."""

import math
from typing import Optional
from pydantic import BaseModel, ConfigDict, Field, field_validator


class CreditCardTransactionPayload(BaseModel):
    """Validated request body containing a single transaction's model features."""

    model_config = ConfigDict(extra="forbid")

    transaction_id: Optional[str] = Field(default="TXN_LIVE", max_length=64)
    Time: float = Field(..., ge=0.0, examples=[86400.0])
    Amount: float = Field(..., ge=0.0, le=5_000_000.0, examples=[149.95])
    V1: float = Field(...)
    V2: float = Field(...)
    V3: float = Field(...)
    V4: float = Field(...)
    V5: float = Field(...)
    V6: float = Field(...)
    V7: float = Field(...)
    V8: float = Field(...)
    V9: float = Field(...)
    V10: float = Field(...)
    V11: float = Field(...)
    V12: float = Field(...)
    V13: float = Field(...)
    V14: float = Field(...)
    V15: float = Field(...)
    V16: float = Field(...)
    V17: float = Field(...)
    V18: float = Field(...)
    V19: float = Field(...)
    V20: float = Field(...)
    V21: float = Field(...)
    V22: float = Field(...)
    V23: float = Field(...)
    V24: float = Field(...)
    V25: float = Field(...)
    V26: float = Field(...)
    V27: float = Field(...)
    V28: float = Field(...)

    @field_validator("*", mode="after")
    @classmethod
    def check_finite_numbers(cls, v: str | float | None) -> str | float | None:
        """Reject non-finite numeric feature values while preserving other fields."""
        if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
            raise ValueError("Numeric features must be finite")
        return v


class PredictionResponse(BaseModel):
    """Prediction outcome and serving metadata returned to API clients."""

    transaction_id: str
    fraud_probability: float = Field(..., ge=0.0, le=1.0)
    is_fraud_pred: int = Field(..., ge=0, le=1)
    decision: str
    threshold_used: float
    model_version: str
    fallback_used: bool
    latency_ms: float
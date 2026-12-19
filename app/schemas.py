from typing import Literal
from pydantic import BaseModel, ConfigDict, Field


class CreditApplication(BaseModel):
    model_config = ConfigDict(extra="forbid")

    checking_status: Literal["<0", "0<=X<200", ">=200", "no checking"]
    duration: int = Field(..., ge=1, le=120, description="Срок кредита в месяцах")
    credit_history: Literal[
        "no credits/all paid",
        "all paid",
        "existing paid",
        "delayed previously",
        "critical/other existing credit",
    ]
    credit_amount: int = Field(..., ge=100, le=100000, description="Сумма кредита")
    savings_status: Literal[
        "<100", "100<=X<500", "500<=X<1000", ">=1000", "no known savings"
    ]
    employment: Literal["unemployed", "<1", "1<=X<4", "4<=X<7", ">=7"]
    age: int = Field(..., ge=18, le=100, description="Возраст заёмщика")
    housing: Literal["rent", "own", "for free"]


class PredictionResponse(BaseModel):
    request_id: str
    model_version: str
    risk_label: Literal["low_risk", "high_risk"]
    risk_class: int
    high_risk_probability: float
    latency_ms: float
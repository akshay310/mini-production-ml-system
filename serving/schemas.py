from typing import Optional, Literal

from pydantic import BaseModel, Field, ConfigDict


class CustomerInput(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
        allow_inf_nan=False
    )

    customerID: str = Field(
        min_length=1,
        max_length=100
    )

    gender: Optional[str] = Field(..., min_length=1)
    SeniorCitizen: Optional[Literal[0, 1]] = Field(...)
    Partner: Optional[str] = Field(..., min_length=1)
    Dependents: Optional[str] = Field(..., min_length=1)

    tenure: Optional[int] = Field(
        ...,
        ge=0,
        le=120
    )

    PhoneService: Optional[str] = Field(..., min_length=1)
    MultipleLines: Optional[str] = Field(..., min_length=1)
    InternetService: Optional[str] = Field(..., min_length=1)
    OnlineSecurity: Optional[str] = Field(..., min_length=1)
    OnlineBackup: Optional[str] = Field(..., min_length=1)
    DeviceProtection: Optional[str] = Field(..., min_length=1)
    TechSupport: Optional[str] = Field(..., min_length=1)
    StreamingTV: Optional[str] = Field(..., min_length=1)
    StreamingMovies: Optional[str] = Field(..., min_length=1)
    Contract: Optional[str] = Field(..., min_length=1)
    PaperlessBilling: Optional[str] = Field(..., min_length=1)
    PaymentMethod: Optional[str] = Field(..., min_length=1)

    MonthlyCharges: Optional[float] = Field(
        ...,
        ge=0,
        le=1000
    )

    TotalCharges: Optional[float] = Field(
        ...,
        ge=0,
        le=120000
    )


class PredictionResponse(BaseModel):

    customerID: str

    churn_probability: float = Field(
        ge=0,
        le=1
    )

    predicted_class: Literal[0, 1]

    prediction: Literal["Churn", "Retained"]

    threshold: float

    model_name: str

    model_version: str

    inference_latency_ms: float

    unknown_categories: list[str]

    missing_features: list[str]


class HealthResponse(BaseModel):

    status: str

    model_loaded: bool

    model_name: Optional[str] = None

    model_version: Optional[str] = None

"""Strict, documented request and response contracts for the REST API."""

from datetime import datetime
from decimal import Decimal
from typing import Annotated, Literal
from uuid import UUID

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictInt,
    StringConstraints,
    model_validator,
)

from retention.database.validation import COLUMNS, validate_predictors

ExternalID = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=128)
]


class PredictorFields(BaseModel):
    model_config = ConfigDict(extra="forbid")

    gender: Literal["Male", "Female"]
    SeniorCitizen: StrictInt = Field(ge=0, le=1)
    Partner: Literal["Yes", "No"]
    Dependents: Literal["Yes", "No"]
    tenure: StrictInt = Field(ge=0)
    PhoneService: Literal["Yes", "No"]
    MultipleLines: Literal["Yes", "No", "No phone service"]
    InternetService: Literal["DSL", "Fiber optic", "No"]
    OnlineSecurity: Literal["Yes", "No", "No internet service"]
    OnlineBackup: Literal["Yes", "No", "No internet service"]
    DeviceProtection: Literal["Yes", "No", "No internet service"]
    TechSupport: Literal["Yes", "No", "No internet service"]
    StreamingTV: Literal["Yes", "No", "No internet service"]
    StreamingMovies: Literal["Yes", "No", "No internet service"]
    Contract: Literal["Month-to-month", "One year", "Two year"]
    PaperlessBilling: Literal["Yes", "No"]
    PaymentMethod: Literal[
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)",
    ]
    MonthlyCharges: Decimal = Field(ge=0, max_digits=12, decimal_places=4)
    TotalCharges: Decimal = Field(ge=0, max_digits=14, decimal_places=4)

    @model_validator(mode="after")
    def validate_business_rules(self):
        try:
            validate_predictors({name: getattr(self, name) for name in COLUMNS})
        except ValueError as exc:
            raise ValueError(str(exc)) from exc
        return self


class CustomerCreate(PredictorFields):
    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "examples": [
                {
                    "external_id": "API-SYNTHETIC-001",
                    "gender": "Female",
                    "SeniorCitizen": 0,
                    "Partner": "Yes",
                    "Dependents": "No",
                    "tenure": 12,
                    "PhoneService": "Yes",
                    "MultipleLines": "No",
                    "InternetService": "DSL",
                    "OnlineSecurity": "Yes",
                    "OnlineBackup": "No",
                    "DeviceProtection": "No",
                    "TechSupport": "Yes",
                    "StreamingTV": "No",
                    "StreamingMovies": "No",
                    "Contract": "One year",
                    "PaperlessBilling": "Yes",
                    "PaymentMethod": "Electronic check",
                    "MonthlyCharges": 55.5,
                    "TotalCharges": 666.0,
                }
            ]
        },
    )

    external_id: ExternalID


class CustomerPatch(BaseModel):
    model_config = ConfigDict(extra="forbid")

    gender: Literal["Male", "Female"] | None = None
    SeniorCitizen: StrictInt | None = Field(default=None, ge=0, le=1)
    Partner: Literal["Yes", "No"] | None = None
    Dependents: Literal["Yes", "No"] | None = None
    tenure: StrictInt | None = Field(default=None, ge=0)
    PhoneService: Literal["Yes", "No"] | None = None
    MultipleLines: Literal["Yes", "No", "No phone service"] | None = None
    InternetService: Literal["DSL", "Fiber optic", "No"] | None = None
    OnlineSecurity: Literal["Yes", "No", "No internet service"] | None = None
    OnlineBackup: Literal["Yes", "No", "No internet service"] | None = None
    DeviceProtection: Literal["Yes", "No", "No internet service"] | None = None
    TechSupport: Literal["Yes", "No", "No internet service"] | None = None
    StreamingTV: Literal["Yes", "No", "No internet service"] | None = None
    StreamingMovies: Literal["Yes", "No", "No internet service"] | None = None
    Contract: Literal["Month-to-month", "One year", "Two year"] | None = None
    PaperlessBilling: Literal["Yes", "No"] | None = None
    PaymentMethod: (
        Literal[
            "Electronic check",
            "Mailed check",
            "Bank transfer (automatic)",
            "Credit card (automatic)",
        ]
        | None
    ) = None
    MonthlyCharges: Decimal | None = Field(
        default=None, ge=0, max_digits=12, decimal_places=4
    )
    TotalCharges: Decimal | None = Field(
        default=None, ge=0, max_digits=14, decimal_places=4
    )


class CustomerResponse(PredictorFields):
    external_id: str
    created_at: datetime
    updated_at: datetime


class PredictionSubject(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "examples": [
                {"customer_id": "API-SYNTHETIC-001"},
                {
                    "customer": {
                        "external_id": "API-SYNTHETIC-001",
                        "gender": "Female",
                        "SeniorCitizen": 0,
                        "Partner": "Yes",
                        "Dependents": "No",
                        "tenure": 12,
                        "PhoneService": "Yes",
                        "MultipleLines": "No",
                        "InternetService": "DSL",
                        "OnlineSecurity": "Yes",
                        "OnlineBackup": "No",
                        "DeviceProtection": "No",
                        "TechSupport": "Yes",
                        "StreamingTV": "No",
                        "StreamingMovies": "No",
                        "Contract": "One year",
                        "PaperlessBilling": "Yes",
                        "PaymentMethod": "Electronic check",
                        "MonthlyCharges": 55.5,
                        "TotalCharges": 666.0,
                    }
                },
            ]
        },
    )

    customer_id: ExternalID | None = None
    customer: CustomerCreate | None = None

    @model_validator(mode="after")
    def require_one_subject(self):
        if (self.customer_id is None) == (self.customer is None):
            raise ValueError("Provide exactly one of customer_id or customer")
        return self


class BatchPredictionRequest(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "examples": [{"customers": [{"customer_id": "API-SYNTHETIC-001"}]}]
        },
    )
    customers: Annotated[list[PredictionSubject], Field(min_length=1, max_length=100)]


class PredictionResponse(BaseModel):
    prediction_id: UUID
    customer_id: str
    churn_probability: float = Field(ge=0, le=1)
    predicted_churn: int = Field(ge=0, le=1)
    threshold: float = Field(ge=0, le=1)
    model_name: str
    model_version: str
    predicted_at: datetime


class BatchPredictionResponse(BaseModel):
    predictions: list[PredictionResponse]
    count: int


class ModelInfoResponse(BaseModel):
    model_name: str
    model_version: str
    model_fingerprint: str
    artifact_fingerprint: str
    threshold: float
    evaluation_metrics: dict[str, float]
    genai_configured: bool


class ErrorResponse(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "error_code": "CUSTOMER_NOT_FOUND",
                "message": "Customer was not found",
                "request_id": "synthetic-request-id",
            }
        }
    )

    error_code: str
    message: str
    request_id: str


class ExplanationResponse(BaseModel):
    explanation_id: str
    prediction_id: str
    explanation_method: str
    explanation_version: str
    explained_output_space: Literal["raw_xgboost_margin"]
    base_value: float
    raw_prediction_margin: float
    raw_churn_probability: float
    calibrated_churn_probability: float
    threshold: float
    predicted_churn: int
    original_feature_contributions: list[dict]
    top_risk_increasing: list[dict]
    top_risk_decreasing: list[dict]
    additivity_residual: float
    explanation_timestamp: str


class RecommendationResponse(BaseModel):
    recommendation_id: str
    prediction_id: str
    explanation_id: str
    generation_source: Literal["llm", "rules", "fallback"]
    provider: str
    model: str
    prompt_version: str
    policy_version: str
    recommendation: dict
    created_at: datetime | None = None


class RecommendationHistoryResponse(BaseModel):
    recommendations: list[RecommendationResponse]
    count: int

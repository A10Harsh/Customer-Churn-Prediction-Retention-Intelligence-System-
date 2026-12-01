"""FastAPI application factory and process-scoped resource lifecycle."""

import hashlib
import json
import os
from contextlib import asynccontextmanager
from pathlib import Path
from threading import Lock

from fastapi import Depends, FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from sqlalchemy import text
from sqlalchemy.exc import IntegrityError, SQLAlchemyError
from starlette.exceptions import HTTPException as StarletteHTTPException

from retention.api.config import APISettings
from retention.api.customers import router as customers_router
from retention.api.dashboard import router as dashboard_router
from retention.api.dependencies import require_api_key
from retention.api.errors import APIError
from retention.api.middleware import RequestContextMiddleware
from retention.api.monitoring import router as monitoring_router
from retention.api.predictions import router as predictions_router
from retention.api.schemas import ModelInfoResponse
from retention.database.connection import (
    create_database_engine,
    make_session_factory,
)
from retention.database.inference import (
    FROZEN_THRESHOLD,
    MODEL_NAME,
    MODEL_VERSION,
    frozen_predictor,
)
from retention.utils.logger import get_logger

logger = get_logger(__name__)
MODEL_METRICS = {
    "average_precision": 0.6729,
    "roc_auc": 0.8502,
    "precision": 0.5551,
    "recall": 0.7406,
    "f1": 0.6346,
}


def _error_response(request: Request, status: int, code: str, message: str):
    return JSONResponse(
        status_code=status,
        content={
            "error_code": code,
            "message": message,
            "request_id": getattr(request.state, "request_id", "unavailable"),
        },
    )


def create_app(
    settings: APISettings | None = None,
    *,
    engine=None,
    session_factory=None,
    predictor=None,
    explanation_service=None,
    recommendation_runner=None,
) -> FastAPI:
    """Create an application; optional resource arguments support isolated tests."""
    api_settings = settings or APISettings.load()
    api_settings.validate()
    owns_engine = engine is None and session_factory is None

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        active_engine = engine
        active_factory = session_factory
        if active_factory is None:
            if active_engine is None:
                active_engine = create_database_engine(check_connectivity=False)
            active_factory = make_session_factory(active_engine)
        elif active_engine is None:
            active_engine = active_factory.kw.get("bind")

        try:
            active_predictor = predictor or frozen_predictor()
            if active_predictor.threshold != FROZEN_THRESHOLD:
                raise ValueError("Frozen predictor threshold validation failed")
            from retention.explainability.service import (
                frozen_explanation_service,
            )

            active_explanation_service = (
                explanation_service or frozen_explanation_service()
            )
            if active_explanation_service.predictor.metadata.get(
                "configuration_sha256"
            ) != active_predictor.metadata.get("configuration_sha256"):
                raise ValueError("Predictor and explanation provenance differ")
            readiness = json.loads(
                Path("artifacts/final_model/readiness.json").read_text(encoding="utf-8")
            )
            artifact_sha = hashlib.sha256(
                Path("artifacts/final_model/predictor.joblib").read_bytes()
            ).hexdigest()
            if artifact_sha != readiness.get("model_sha256"):
                raise ValueError("Frozen model artifact fingerprint mismatch")
            if active_predictor.metadata.get("configuration_sha256") != readiness.get(
                "configuration_sha256"
            ):
                raise ValueError("Frozen configuration fingerprint mismatch")
            application.state.engine = active_engine
            application.state.session_factory = active_factory
            application.state.predictor = active_predictor
            application.state.explanation_service = active_explanation_service
            application.state.artifact_fingerprint = artifact_sha
            application.state.inference_lock = Lock()
            application.state.recommendation_runner = recommendation_runner
            yield
        finally:
            if owns_engine and active_engine is not None:
                active_engine.dispose()

    application = FastAPI(
        title="Customer Retention Intelligence API",
        description=(
            "Validated customer, frozen calibrated churn prediction, SHAP "
            "explanation, and optional retention recommendation endpoints."
        ),
        version="1.0.0",
        openapi_tags=[
            {
                "name": "health",
                "description": "Liveness and required-dependency readiness.",
            },
            {
                "name": "model",
                "description": "Metadata for the trusted frozen candidate model.",
            },
            {
                "name": "customers",
                "description": "Validated customer records and updates.",
            },
            {
                "name": "predictions",
                "description": "Calibrated inference and immutable history.",
            },
            {
                "name": "explanations",
                "description": "Prediction-bound raw-margin SHAP explanations.",
            },
            {
                "name": "recommendations",
                "description": "Optional recommendation generation and history.",
            },
            {
                "name": "monitoring",
                "description": "Read-only generated monitoring summaries.",
            },
            {
                "name": "dashboard",
                "description": "Read-only current portfolio analytics.",
            },
        ],
        openapi_url="/openapi.json",
        docs_url="/docs",
        redoc_url="/redoc",
        lifespan=lifespan,
    )
    application.state.settings = api_settings
    application.add_middleware(
        CORSMiddleware,
        allow_origins=list(api_settings.allowed_origins),
        allow_credentials=False,
        allow_methods=["GET", "POST", "PATCH", "OPTIONS"],
        allow_headers=["Content-Type", "X-API-Key", "X-Request-ID"],
        expose_headers=["X-Request-ID"],
    )
    application.add_middleware(
        RequestContextMiddleware,
        max_request_bytes=api_settings.max_request_bytes,
        request_timeout_seconds=api_settings.request_timeout_seconds,
    )

    @application.exception_handler(APIError)
    async def api_error_handler(request: Request, exc: APIError):
        return _error_response(request, exc.status_code, exc.code, exc.message)

    @application.exception_handler(RequestValidationError)
    async def validation_error_handler(request: Request, exc: RequestValidationError):
        return _error_response(
            request, 422, "VALIDATION_ERROR", "Request validation failed"
        )

    @application.exception_handler(StarletteHTTPException)
    async def http_error_handler(request: Request, exc: StarletteHTTPException):
        codes = {
            401: ("UNAUTHORIZED", "Authentication is required"),
            403: ("FORBIDDEN", "Operation is not permitted"),
            404: ("NOT_FOUND", "Resource was not found"),
            405: ("METHOD_NOT_ALLOWED", "HTTP method is not allowed"),
        }
        code, message = codes.get(
            exc.status_code, ("HTTP_ERROR", "Request could not be completed")
        )
        return _error_response(request, exc.status_code, code, message)

    @application.exception_handler(IntegrityError)
    async def integrity_error_handler(request: Request, exc: IntegrityError):
        return _error_response(
            request,
            409,
            "DATABASE_CONFLICT",
            "The requested change conflicts with stored data",
        )

    @application.exception_handler(SQLAlchemyError)
    async def database_error_handler(request: Request, exc: SQLAlchemyError):
        return _error_response(
            request, 503, "DATABASE_UNAVAILABLE", "Database operation failed"
        )

    @application.exception_handler(LookupError)
    async def not_found_handler(request: Request, exc: LookupError):
        return _error_response(
            request, 404, "RECORD_NOT_FOUND", "Requested record was not found"
        )

    @application.exception_handler(ValueError)
    async def value_error_handler(request: Request, exc: ValueError):
        return _error_response(
            request, 422, "INVALID_REQUEST", "Request could not be processed"
        )

    @application.exception_handler(Exception)
    async def unexpected_error_handler(request: Request, exc: Exception):
        logger.error(
            "request_id=%s unexpected_error=%s",
            getattr(request.state, "request_id", "unavailable"),
            type(exc).__name__,
        )
        return _error_response(
            request, 500, "INTERNAL_ERROR", "An unexpected server error occurred"
        )

    @application.get("/health/live", tags=["health"])
    def liveness():
        """Process liveness; intentionally independent of external dependencies."""
        return {"status": "alive"}

    @application.get("/health/ready", tags=["health"])
    def readiness(request: Request):
        """Model and database readiness plus non-blocking optional GenAI status."""
        factory = getattr(request.app.state, "session_factory", None)
        model_ready = getattr(request.app.state, "predictor", None) is not None
        database_ready = False
        if factory is not None:
            bind = factory.kw.get("bind")
            if bind is not None:
                try:
                    with bind.connect() as connection:
                        connection.execute(text("SELECT 1"))
                    database_ready = True
                except SQLAlchemyError:
                    database_ready = False
        genai_configured = bool(os.getenv("GOOGLE_API_KEY"))
        ready = model_ready and database_ready
        return JSONResponse(
            status_code=200 if ready else 503,
            content={
                "status": "ready" if ready else "not_ready",
                "dependencies": {
                    "model": "available" if model_ready else "unavailable",
                    "database": "available" if database_ready else "unavailable",
                    "genai": {
                        "optional": True,
                        "configured": genai_configured,
                    },
                },
            },
        )

    @application.get(
        f"{api_settings.api_prefix}/model/info",
        response_model=ModelInfoResponse,
        tags=["model"],
        dependencies=[Depends(require_api_key)],
        responses={
            401: {"description": "Authentication failed"},
            503: {"description": "Model is unavailable"},
        },
    )
    def model_info(request: Request):
        """Return approved model metadata without paths, secrets, or row-level data."""
        model = request.app.state.predictor
        return ModelInfoResponse(
            model_name=MODEL_NAME,
            model_version=MODEL_VERSION,
            model_fingerprint=model.metadata["configuration_sha256"],
            artifact_fingerprint=request.app.state.artifact_fingerprint,
            threshold=FROZEN_THRESHOLD,
            evaluation_metrics=MODEL_METRICS,
            genai_configured=bool(os.getenv("GOOGLE_API_KEY")),
        )

    application.include_router(customers_router, prefix=api_settings.api_prefix)
    application.include_router(predictions_router, prefix=api_settings.api_prefix)
    application.include_router(dashboard_router, prefix=api_settings.api_prefix)
    application.include_router(monitoring_router, prefix=api_settings.api_prefix)
    return application


app = create_app()

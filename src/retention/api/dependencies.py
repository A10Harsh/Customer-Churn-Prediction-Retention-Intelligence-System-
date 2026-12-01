"""FastAPI dependencies for shared process resources and authentication."""

import secrets
from collections.abc import Iterator

from fastapi import Header, Request
from sqlalchemy.orm import Session

from retention.api.errors import APIError


def require_api_key(
    request: Request,
    x_api_key: str | None = Header(default=None, description="Service API key"),
) -> None:
    settings = request.app.state.settings
    expected = settings.api_key
    if expected is None:
        if settings.requires_api_key:
            raise APIError(
                503, "AUTHENTICATION_UNAVAILABLE", "Authentication is unavailable"
            )
        return
    if x_api_key is None or not secrets.compare_digest(
        expected.encode("utf-8"), x_api_key.encode("utf-8")
    ):
        raise APIError(401, "UNAUTHORIZED", "A valid API key is required")


def get_session(request: Request) -> Iterator[Session]:
    factory = getattr(request.app.state, "session_factory", None)
    if factory is None:
        raise APIError(503, "DATABASE_UNAVAILABLE", "Database is unavailable")
    session = factory()
    try:
        yield session
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def get_session_factory(request: Request):
    factory = getattr(request.app.state, "session_factory", None)
    if factory is None:
        raise APIError(503, "DATABASE_UNAVAILABLE", "Database is unavailable")
    return factory


def get_predictor(request: Request):
    predictor = getattr(request.app.state, "predictor", None)
    if predictor is None:
        raise APIError(503, "MODEL_UNAVAILABLE", "Prediction model is unavailable")
    return predictor


def get_explanation_service(request: Request):
    service = getattr(request.app.state, "explanation_service", None)
    if service is None:
        raise APIError(503, "MODEL_UNAVAILABLE", "Explanation service is unavailable")
    return service


def get_inference_lock(request: Request):
    return request.app.state.inference_lock


def get_recommendation_runner(request: Request):
    runner = getattr(request.app.state, "recommendation_runner", None)
    if runner is None:
        from retention.genai.service import recommend_prediction

        runner = recommend_prediction
    return runner

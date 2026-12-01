"""Versioned prediction, explanation, and recommendation routes."""

from threading import Lock
from typing import Annotated
from uuid import UUID

import pandas as pd
from fastapi import APIRouter, Depends, Query, Request
from sqlalchemy import select
from sqlalchemy.orm import Session

from retention.api.dependencies import (
    get_explanation_service,
    get_inference_lock,
    get_predictor,
    get_recommendation_runner,
    get_session,
    get_session_factory,
    require_api_key,
)
from retention.api.errors import APIError
from retention.api.schemas import (
    BatchPredictionRequest,
    BatchPredictionResponse,
    ErrorResponse,
    ExplanationResponse,
    PredictionResponse,
    PredictionSubject,
    RecommendationHistoryResponse,
    RecommendationResponse,
)
from retention.database.connection import session_scope
from retention.database.explanations import (
    explain_prediction,
    get_prediction_explanation,
)
from retention.database.inference import (
    FROZEN_THRESHOLD,
    MODEL_NAME,
    MODEL_VERSION,
    predict_and_persist,
)
from retention.database.models import Explanation, RecommendationRecord
from retention.database.repository import (
    customer_history,
    get_customer,
    get_prediction,
    insert_prediction,
    list_predictions,
    upsert_customer,
)
from retention.database.validation import customer_predictors, validate_predictors
from retention.explainability.schemas import CustomerExplanation

ERROR_RESPONSES = {
    code: {"model": ErrorResponse, "description": description}
    for code, description in {
        400: "Identifier is malformed",
        401: "Authentication failed",
        404: "Required record does not exist",
        409: "Conflict or missing prerequisite",
        413: "Request body is too large",
        422: "Validation, batch, or pagination error",
        500: "Unexpected server error",
        503: "Required dependency is unavailable",
    }.items()
}

router = APIRouter(
    tags=["predictions"],
    dependencies=[Depends(require_api_key)],
    responses=ERROR_RESPONSES,
)
SessionDep = Annotated[Session, Depends(get_session)]
SessionFactoryDep = Annotated[object, Depends(get_session_factory)]
PredictorDep = Annotated[object, Depends(get_predictor)]
ExplainerDep = Annotated[object, Depends(get_explanation_service)]
InferenceLockDep = Annotated[Lock, Depends(get_inference_lock)]
RecommendationRunnerDep = Annotated[object, Depends(get_recommendation_runner)]


def _page(request: Request, limit: int | None, offset: int) -> tuple[int, int]:
    settings = request.app.state.settings
    page_size = settings.default_page_size if limit is None else limit
    if (
        isinstance(offset, bool)
        or offset < 0
        or offset > settings.max_offset
        or page_size < 1
        or page_size > settings.max_page_size
    ):
        raise APIError(
            422, "INVALID_PAGINATION", "Pagination is outside configured limits"
        )
    return page_size, offset


def _prediction_response(session: Session, prediction) -> PredictionResponse:
    return PredictionResponse(
        prediction_id=prediction.id,
        customer_id=prediction.customer.external_id,
        churn_probability=float(prediction.churn_probability),
        predicted_churn=prediction.predicted_churn,
        threshold=float(prediction.threshold),
        model_name=prediction.model_name,
        model_version=prediction.model_version,
        predicted_at=prediction.predicted_at,
    )


def _find_prediction(session: Session, prediction_id: str):
    try:
        prediction = get_prediction(session, prediction_id)
    except ValueError as exc:
        raise APIError(
            400, "INVALID_PREDICTION_ID", "Prediction identifier is invalid"
        ) from exc
    if prediction is None:
        raise APIError(404, "PREDICTION_NOT_FOUND", "Prediction was not found")
    return prediction


def _validate_subjects(
    session: Session, subjects: list[PredictionSubject]
) -> tuple[list[str], list[dict]]:
    identifiers = []
    records = []
    seen = set()
    for subject in subjects:
        if subject.customer is not None:
            external_id = subject.customer.external_id
            predictors = validate_predictors(
                subject.customer.model_dump(exclude={"external_id"})
            )
        else:
            external_id = subject.customer_id
            customer = get_customer(session, external_id)
            if customer is None:
                raise APIError(404, "CUSTOMER_NOT_FOUND", "Customer was not found")
            predictors = validate_predictors(customer_predictors(customer))
        if external_id in seen:
            raise APIError(
                422,
                "DUPLICATE_BATCH_CUSTOMER",
                "Batch customer identifiers must be unique",
            )
        seen.add(external_id)
        identifiers.append(external_id)
        records.append(predictors)
    return identifiers, records


def _explanation_response(value: CustomerExplanation) -> ExplanationResponse:
    payload = value.to_dict()
    return ExplanationResponse(
        explanation_id=payload["explanation_id"],
        prediction_id=payload["prediction_id"],
        explanation_method=payload["explanation_method"],
        explanation_version=payload["explanation_version"],
        explained_output_space=payload["explained_output_space"],
        base_value=payload["base_value"],
        raw_prediction_margin=payload["raw_prediction_margin"],
        raw_churn_probability=payload["raw_churn_probability"],
        calibrated_churn_probability=payload["calibrated_churn_probability"],
        threshold=payload["threshold"],
        predicted_churn=payload["predicted_churn"],
        original_feature_contributions=payload["original_feature_contributions"],
        top_risk_increasing=payload["top_risk_increasing"],
        top_risk_decreasing=payload["top_risk_decreasing"],
        additivity_residual=payload["additivity_residual"],
        explanation_timestamp=payload["explanation_timestamp"],
    )


def _recommendation_response(result) -> RecommendationResponse:
    return RecommendationResponse(
        recommendation_id=result.id,
        prediction_id=result.prediction_id,
        explanation_id=result.explanation_id,
        generation_source=result.generation_source,
        provider=result.provider,
        model=result.model,
        prompt_version=result.prompt_version,
        policy_version=result.policy_version,
        recommendation=result.recommendation.model_dump(mode="json"),
        created_at=result.created_at,
    )


@router.post("/predictions", response_model=PredictionResponse, status_code=201)
def create_prediction(
    body: PredictionSubject,
    session: SessionDep,
    factory: SessionFactoryDep,
    predictor: PredictorDep,
    inference_lock: InferenceLockDep,
) -> PredictionResponse:
    identifiers, records = _validate_subjects(session, [body])
    with inference_lock:
        prediction_id, _ = predict_and_persist(
            factory,
            identifiers[0],
            records[0],
            predictor=predictor,
        )
    prediction = _find_prediction(session, prediction_id)
    return _prediction_response(session, prediction)


@router.post(
    "/predictions/batch", response_model=BatchPredictionResponse, status_code=201
)
def create_batch_predictions(
    body: BatchPredictionRequest,
    request: Request,
    factory: SessionFactoryDep,
    predictor: PredictorDep,
    inference_lock: InferenceLockDep,
) -> BatchPredictionResponse:
    if len(body.customers) > request.app.state.settings.max_batch_size:
        raise APIError(
            422, "BATCH_LIMIT_EXCEEDED", "Batch exceeds the configured limit"
        )
    ids = []
    with session_scope(factory) as session:
        identifiers, records = _validate_subjects(session, body.customers)
        with inference_lock:
            results = predictor.predict(pd.DataFrame(records))
        if len(results) != len(records):
            raise APIError(
                503, "MODEL_UNAVAILABLE", "Batch inference returned an invalid result"
            )
        for external_id, predictors, result in zip(
            identifiers, records, results.to_dict(orient="records"), strict=True
        ):
            probability = float(result["churn_probability"])
            threshold = float(result["threshold"])
            if threshold != FROZEN_THRESHOLD:
                raise APIError(
                    503, "MODEL_UNAVAILABLE", "Frozen threshold validation failed"
                )
            customer = upsert_customer(session, external_id, predictors)
            prediction = insert_prediction(
                session,
                customer=customer,
                probability=probability,
                predicted_churn=int(result["predicted_churn"]),
                threshold=threshold,
                model_name=MODEL_NAME,
                model_version=MODEL_VERSION,
                model_fingerprint=predictor.metadata["configuration_sha256"],
                snapshot=predictors,
            )
            ids.append(prediction.id)
    with session_scope(factory) as session:
        predictions = [get_prediction(session, prediction_id) for prediction_id in ids]
        response = [
            _prediction_response(session, prediction) for prediction in predictions
        ]
    return BatchPredictionResponse(predictions=response, count=len(response))


@router.get("/predictions", response_model=list[PredictionResponse])
def list_all_predictions(
    request: Request,
    session: SessionDep,
    limit: int | None = Query(default=None, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
) -> list[PredictionResponse]:
    page_size, page_offset = _page(request, limit, offset)
    try:
        return [
            _prediction_response(session, row)
            for row in list_predictions(session, limit=page_size, offset=page_offset)
        ]
    except ValueError as exc:
        raise APIError(
            422, "INVALID_PAGINATION", "Pagination is outside configured limits"
        ) from exc


@router.get("/predictions/{prediction_id}", response_model=PredictionResponse)
def get_one_prediction(prediction_id: str, session: SessionDep) -> PredictionResponse:
    return _prediction_response(session, _find_prediction(session, prediction_id))


@router.get(
    "/customers/{customer_id}/predictions", response_model=list[PredictionResponse]
)
def get_customer_predictions(
    customer_id: str,
    request: Request,
    session: SessionDep,
    limit: int | None = Query(default=None, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
) -> list[PredictionResponse]:
    page_size, page_offset = _page(request, limit, offset)
    try:
        customer = get_customer(session, customer_id)
        if customer is None:
            raise APIError(404, "CUSTOMER_NOT_FOUND", "Customer was not found")
        rows = customer_history(
            session, customer_id, limit=page_size, offset=page_offset
        )
        return [_prediction_response(session, row) for row in rows]
    except ValueError as exc:
        raise APIError(
            422, "INVALID_CUSTOMER_ID", "Customer identifier is invalid"
        ) from exc


@router.post(
    "/predictions/{prediction_id}/explanation",
    response_model=ExplanationResponse,
    tags=["explanations"],
)
def post_explanation(
    prediction_id: str,
    factory: SessionFactoryDep,
    explanation_service: ExplainerDep,
    inference_lock: InferenceLockDep,
    top_k: int = Query(default=5, ge=1, le=19),
) -> ExplanationResponse:
    with inference_lock:
        try:
            explanation = explain_prediction(
                factory,
                prediction_id,
                service=explanation_service,
                top_k=top_k,
            )
        except LookupError as exc:
            message = str(exc)
            if message == "Prediction not found":
                raise APIError(
                    404, "PREDICTION_NOT_FOUND", "Prediction was not found"
                ) from exc
            raise APIError(
                409,
                "MODEL_PROVENANCE_MISMATCH",
                "Prediction is incompatible with the frozen model",
            ) from exc
        except ValueError as exc:
            if "Invalid prediction identifier" in str(exc):
                raise APIError(
                    400, "INVALID_PREDICTION_ID", "Prediction identifier is invalid"
                ) from exc
            raise APIError(
                409,
                "MODEL_PROVENANCE_MISMATCH",
                "Prediction is incompatible with the frozen model",
            ) from exc
    return _explanation_response(explanation)


@router.get(
    "/predictions/{prediction_id}/explanation",
    response_model=ExplanationResponse,
    tags=["explanations"],
)
def get_explanation(
    prediction_id: str,
    session: SessionDep,
    explanation_service: ExplainerDep,
    top_k: int = Query(default=5, ge=1, le=19),
) -> ExplanationResponse:
    prediction = _find_prediction(session, prediction_id)
    if (
        prediction.model_name != MODEL_NAME
        or prediction.model_version != MODEL_VERSION
        or prediction.model_fingerprint
        != explanation_service.predictor.metadata.get("configuration_sha256")
        or float(prediction.threshold) != FROZEN_THRESHOLD
    ):
        raise APIError(
            409,
            "MODEL_PROVENANCE_MISMATCH",
            "Prediction is incompatible with the frozen model",
        )
    try:
        stored = get_prediction_explanation(
            session,
            prediction_id,
            explainer_fingerprint=explanation_service.fingerprint,
            top_k=top_k,
        )
    except ValueError as exc:
        raise APIError(
            400, "INVALID_PREDICTION_ID", "Prediction identifier is invalid"
        ) from exc
    if stored is None:
        raise APIError(404, "EXPLANATION_NOT_FOUND", "No matching explanation exists")
    return _explanation_response(CustomerExplanation.from_dict(stored.full_payload))


@router.post(
    "/predictions/{prediction_id}/recommendation",
    response_model=RecommendationResponse,
    tags=["recommendations"],
)
def post_recommendation(
    prediction_id: str,
    factory: SessionFactoryDep,
    runner: RecommendationRunnerDep,
    regenerate_fallback: bool = Query(default=False),
) -> RecommendationResponse:
    try:
        parsed_id = UUID(prediction_id)
    except ValueError as exc:
        raise APIError(
            400, "INVALID_PREDICTION_ID", "Prediction identifier is invalid"
        ) from exc
    with session_scope(factory) as session:
        prediction = get_prediction(session, parsed_id)
        if prediction is None:
            raise APIError(404, "PREDICTION_NOT_FOUND", "Prediction was not found")
        has_explanation = session.scalar(
            select(Explanation.id)
            .where(Explanation.prediction_id == parsed_id)
            .limit(1)
        )
        if has_explanation is None:
            raise APIError(409, "EXPLANATION_REQUIRED", "Generate an explanation first")
    try:
        result = runner(
            factory,
            prediction_id,
            regenerate_fallback=regenerate_fallback,
        )
    except LookupError as exc:
        message = str(exc)
        if message == "Prediction not found":
            raise APIError(
                404, "PREDICTION_NOT_FOUND", "Prediction was not found"
            ) from exc
        if message == "Prediction explanation not found":
            raise APIError(
                409, "EXPLANATION_REQUIRED", "Generate an explanation first"
            ) from exc
        raise APIError(
            404, "RECORD_NOT_FOUND", "Required record was not found"
        ) from exc
    except ValueError as exc:
        if "Invalid" in str(exc) or "UUID" in str(exc):
            raise APIError(
                400, "INVALID_PREDICTION_ID", "Prediction identifier is invalid"
            ) from exc
        raise APIError(
            503, "RECOMMENDATION_UNAVAILABLE", "Recommendation service is unavailable"
        ) from exc
    return _recommendation_response(result)


@router.get(
    "/predictions/{prediction_id}/recommendations",
    response_model=RecommendationHistoryResponse,
    tags=["recommendations"],
)
def get_recommendations(
    prediction_id: str,
    session: SessionDep,
    request: Request,
    limit: int | None = Query(default=None, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
) -> RecommendationHistoryResponse:
    _find_prediction(session, prediction_id)
    try:
        parsed_id = UUID(prediction_id)
    except ValueError as exc:
        raise APIError(
            400, "INVALID_PREDICTION_ID", "Prediction identifier is invalid"
        ) from exc
    page_size, page_offset = _page(request, limit, offset)
    rows = session.scalars(
        select(RecommendationRecord)
        .where(RecommendationRecord.prediction_id == parsed_id)
        .order_by(
            RecommendationRecord.created_at.desc(),
            RecommendationRecord.id.desc(),
        )
        .limit(page_size)
        .offset(page_offset)
    ).all()
    from retention.genai.schemas import Recommendation

    responses = [
        RecommendationResponse(
            recommendation_id=str(row.id),
            prediction_id=str(row.prediction_id),
            explanation_id=str(row.explanation_id),
            generation_source=row.generation_source,
            provider=row.provider,
            model=row.model,
            prompt_version=row.prompt_version,
            policy_version=row.policy_version,
            recommendation=Recommendation.model_validate(row.payload).model_dump(
                mode="json"
            ),
            created_at=row.created_at,
        )
        for row in rows
    ]
    return RecommendationHistoryResponse(
        recommendations=responses, count=len(responses)
    )

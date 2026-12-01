"""Versioned customer management routes."""

from typing import Annotated

from fastapi import APIRouter, Depends, Query, Request
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from retention.api.dependencies import get_session, require_api_key
from retention.api.errors import APIError
from retention.api.schemas import (
    CustomerCreate,
    CustomerPatch,
    CustomerResponse,
    ErrorResponse,
)
from retention.database.repository import (
    create_customer,
    get_customer,
    list_customers,
    update_customer,
)
from retention.database.validation import customer_predictors, validate_predictors

ERROR_RESPONSES = {
    code: {"model": ErrorResponse, "description": description}
    for code, description in {
        401: "Authentication failed",
        404: "Customer does not exist",
        409: "Customer identifier conflict",
        413: "Request body is too large",
        422: "Validation or pagination error",
        500: "Unexpected server error",
        503: "Database unavailable",
    }.items()
}

router = APIRouter(
    prefix="/customers",
    tags=["customers"],
    dependencies=[Depends(require_api_key)],
    responses=ERROR_RESPONSES,
)
SessionDep = Annotated[Session, Depends(get_session)]


def _response(customer) -> CustomerResponse:
    payload = customer_predictors(customer)
    payload.update(
        external_id=customer.external_id,
        created_at=customer.created_at,
        updated_at=customer.updated_at,
    )
    return CustomerResponse.model_validate(payload)


def _pagination(request: Request, limit: int | None, offset: int) -> tuple[int, int]:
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


@router.post("", response_model=CustomerResponse, status_code=201)
def create(
    body: CustomerCreate,
    session: SessionDep,
) -> CustomerResponse:
    try:
        customer = create_customer(
            session, body.external_id, body.model_dump(exclude={"external_id"})
        )
        session.commit()
    except IntegrityError as exc:
        session.rollback()
        raise APIError(
            409, "CUSTOMER_CONFLICT", "Customer identifier already exists"
        ) from exc
    return _response(customer)


@router.get("", response_model=list[CustomerResponse])
def list_all(
    request: Request,
    session: SessionDep,
    limit: int | None = Query(default=None, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
) -> list[CustomerResponse]:
    page_size, page_offset = _pagination(request, limit, offset)
    try:
        return [
            _response(row)
            for row in list_customers(session, limit=page_size, offset=page_offset)
        ]
    except ValueError as exc:
        raise APIError(
            422, "INVALID_PAGINATION", "Pagination is outside configured limits"
        ) from exc


@router.get("/{customer_id}", response_model=CustomerResponse)
def get_one(customer_id: str, session: SessionDep) -> CustomerResponse:
    try:
        customer = get_customer(session, customer_id)
    except ValueError as exc:
        raise APIError(
            422, "INVALID_CUSTOMER_ID", "Customer identifier is invalid"
        ) from exc
    if customer is None:
        raise APIError(404, "CUSTOMER_NOT_FOUND", "Customer was not found")
    return _response(customer)


@router.patch("/{customer_id}", response_model=CustomerResponse)
def patch(
    customer_id: str,
    body: CustomerPatch,
    session: SessionDep,
) -> CustomerResponse:
    try:
        customer = get_customer(session, customer_id)
        if customer is None:
            raise APIError(404, "CUSTOMER_NOT_FOUND", "Customer was not found")
        merged = customer_predictors(customer)
        merged.update(body.model_dump(exclude_unset=True))
        normalized = validate_predictors(merged)
        updated = update_customer(session, customer_id, normalized)
        if updated is None:
            raise APIError(404, "CUSTOMER_NOT_FOUND", "Customer was not found")
        session.commit()
    except ValueError as exc:
        session.rollback()
        raise APIError(
            422, "INVALID_CUSTOMER", "Updated customer record is invalid"
        ) from exc
    return _response(updated)

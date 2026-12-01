"""Read-only portfolio aggregates over each customer's latest prediction."""

from typing import Annotated

from fastapi import APIRouter, Depends, Query, Request
from pydantic import BaseModel
from sqlalchemy import String, case, func, select
from sqlalchemy.orm import Session

from retention.api.dependencies import get_session, require_api_key
from retention.api.errors import APIError
from retention.api.schemas import ErrorResponse
from retention.database.models import Customer, Prediction

router = APIRouter(
    prefix="/dashboard",
    tags=["dashboard"],
    dependencies=[Depends(require_api_key)],
    responses={
        401: {"model": ErrorResponse, "description": "Authentication failed"},
        422: {"model": ErrorResponse, "description": "Invalid pagination"},
        503: {"model": ErrorResponse, "description": "Database unavailable"},
    },
)
SessionDep = Annotated[Session, Depends(get_session)]


class RiskGroup(BaseModel):
    label: str
    customers: int
    high_risk: int
    average_probability: float | None


class PriorityCustomer(BaseModel):
    customer_id: str
    prediction_id: str
    churn_probability: float
    predicted_churn: int
    predicted_at: str
    contract: str
    tenure: int
    internet_service: str
    monthly_charges: float


class PortfolioResponse(BaseModel):
    total_customers: int
    scored_customers: int
    high_risk_customers: int
    high_risk_percentage: float | None
    average_probability: float | None
    high_risk_monthly_charges_exposure: float | None
    probability_distribution: list[RiskGroup]
    class_distribution: list[RiskGroup]
    contract_distribution: list[RiskGroup]
    tenure_distribution: list[RiskGroup]
    internet_distribution: list[RiskGroup]
    priority_customers: list[PriorityCustomer]
    limit: int
    offset: int


def _groups(session: Session, base, label):
    rows = session.execute(
        select(
            label.label("label"),
            func.count().label("customers"),
            func.sum(case((base.c.predicted_churn == 1, 1), else_=0)).label(
                "high_risk"
            ),
            func.avg(base.c.churn_probability).label("average_probability"),
        )
        .select_from(base)
        .group_by(label)
        .order_by(label)
    ).all()
    return [
        RiskGroup(
            label=str(row.label),
            customers=row.customers,
            high_risk=row.high_risk,
            average_probability=(
                float(row.average_probability)
                if row.average_probability is not None
                else None
            ),
        )
        for row in rows
    ]


@router.get("/portfolio", response_model=PortfolioResponse)
def portfolio(
    request: Request,
    session: SessionDep,
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
) -> PortfolioResponse:
    """Return exact current portfolio metrics and a bounded priority queue."""
    settings = request.app.state.settings
    if limit > settings.max_page_size or offset > settings.max_offset:
        raise APIError(
            422, "INVALID_PAGINATION", "Pagination is outside configured limits"
        )

    ranked = select(
        Prediction.customer_id,
        Prediction.id.label("prediction_id"),
        Prediction.churn_probability,
        Prediction.predicted_churn,
        Prediction.predicted_at,
        func.row_number()
        .over(
            partition_by=Prediction.customer_id,
            order_by=(Prediction.predicted_at.desc(), Prediction.id.desc()),
        )
        .label("position"),
    ).subquery()
    base = (
        select(
            Customer.external_id.label("customer_id"),
            Customer.contract,
            Customer.tenure,
            Customer.internet_service,
            Customer.monthly_charges,
            ranked.c.prediction_id,
            ranked.c.churn_probability,
            ranked.c.predicted_churn,
            ranked.c.predicted_at,
        )
        .join(ranked, (ranked.c.customer_id == Customer.id) & (ranked.c.position == 1))
        .cte("current_risk")
    )
    total_customers = session.scalar(select(func.count(Customer.id))) or 0
    scored, high_risk, average, exposure = session.execute(
        select(
            func.count(),
            func.sum(case((base.c.predicted_churn == 1, 1), else_=0)),
            func.avg(base.c.churn_probability),
            func.sum(
                case(
                    (base.c.predicted_churn == 1, base.c.monthly_charges),
                    else_=0,
                )
            ),
        ).select_from(base)
    ).one()
    probability_bucket = case(
        (base.c.churn_probability >= 1, "1.0"),
        else_=func.concat(
            func.floor(base.c.churn_probability * 10).cast(String), "/10"
        ),
    )
    tenure_group = case(
        (base.c.tenure < 12, "0–11 months"),
        (base.c.tenure < 24, "12–23 months"),
        (base.c.tenure < 48, "24–47 months"),
        else_="48+ months",
    )
    queue = session.execute(
        select(base)
        .order_by(base.c.churn_probability.desc(), base.c.customer_id.asc())
        .limit(limit)
        .offset(offset)
    ).all()
    return PortfolioResponse(
        total_customers=total_customers,
        scored_customers=scored,
        high_risk_customers=high_risk or 0,
        high_risk_percentage=(100 * (high_risk or 0) / scored if scored else None),
        average_probability=float(average) if average is not None else None,
        high_risk_monthly_charges_exposure=(float(exposure) if scored else None),
        probability_distribution=_groups(session, base, probability_bucket),
        class_distribution=_groups(session, base, base.c.predicted_churn),
        contract_distribution=_groups(session, base, base.c.contract),
        tenure_distribution=_groups(session, base, tenure_group),
        internet_distribution=_groups(session, base, base.c.internet_service),
        priority_customers=[
            PriorityCustomer(
                customer_id=row.customer_id,
                prediction_id=str(row.prediction_id),
                churn_probability=float(row.churn_probability),
                predicted_churn=row.predicted_churn,
                predicted_at=row.predicted_at.isoformat(),
                contract=row.contract,
                tenure=row.tenure,
                internet_service=row.internet_service,
                monthly_charges=float(row.monthly_charges),
            )
            for row in queue
        ],
        limit=limit,
        offset=offset,
    )

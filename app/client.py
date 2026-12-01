"""Bounded, synchronous FastAPI client with safe UI-facing failures."""

from urllib.parse import quote

import httpx

from app.config import DashboardSettings


class DashboardAPIError(Exception):
    def __init__(self, message: str, *, status_code: int | None = None):
        super().__init__(message)
        self.status_code = status_code


class APIClient:
    def __init__(self, settings: DashboardSettings, transport=None):
        settings.validate()
        headers = {"Accept": "application/json"}
        if settings.api_key:
            headers["X-API-Key"] = settings.api_key
        self.settings = settings
        self._client = httpx.Client(
            base_url=settings.api_url.rstrip("/"),
            headers=headers,
            timeout=httpx.Timeout(settings.timeout_seconds),
            transport=transport,
        )

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def close(self):
        self._client.close()

    def _request(self, method: str, path: str, **kwargs):
        try:
            response = self._client.request(method, path, **kwargs)
        except (httpx.ConnectError, httpx.ConnectTimeout) as exc:
            raise DashboardAPIError(
                "The API is unavailable. Check that FastAPI is running."
            ) from exc
        except httpx.TimeoutException as exc:
            raise DashboardAPIError(
                "The API request timed out. Please try again."
            ) from exc
        except httpx.RequestError as exc:
            raise DashboardAPIError("The API request could not be completed.") from exc
        if response.is_error:
            messages = {
                400: "The identifier is invalid.",
                401: "The dashboard API key is missing or invalid.",
                403: "Access to this resource was denied.",
                404: "The requested record was not found.",
                409: "This request conflicts with stored data or needs a prerequisite.",
                413: "The request is too large.",
                422: "The submitted data did not pass validation.",
                503: "A required API dependency is unavailable.",
            }
            safe = messages.get(
                response.status_code, "The API could not complete the request."
            )
            try:
                payload = response.json()
                detail = payload.get("message")
                if isinstance(detail, str) and response.status_code in {
                    400,
                    404,
                    409,
                    422,
                }:
                    safe = detail
                request_id = payload.get("request_id")
            except (ValueError, AttributeError):
                request_id = None
            if request_id:
                safe = f"{safe} Request ID: {request_id}"
            raise DashboardAPIError(safe, status_code=response.status_code)
        try:
            return response.json()
        except ValueError as exc:
            raise DashboardAPIError("The API returned an invalid response.") from exc

    def readiness(self):
        return self._request("GET", "/health/ready")

    def model_info(self):
        return self._request("GET", "/api/v1/model/info")

    def portfolio(self, *, limit=20, offset=0):
        return self._request(
            "GET", "/api/v1/dashboard/portfolio", params=self._page(limit, offset)
        )

    def _page(self, limit: int, offset: int) -> dict:
        if not 1 <= limit <= 100 or not 0 <= offset <= 10000:
            raise ValueError("Pagination is outside supported limits")
        return {"limit": limit, "offset": offset}

    @staticmethod
    def _id(value: str) -> str:
        if not value or len(value) > 128:
            raise ValueError("A valid identifier is required")
        return quote(value, safe="")

    def customers(self, *, limit=50, offset=0):
        return self._request(
            "GET", "/api/v1/customers", params=self._page(limit, offset)
        )

    def customer(self, customer_id):
        return self._request("GET", f"/api/v1/customers/{self._id(customer_id)}")

    def create_customer(self, payload):
        return self._request("POST", "/api/v1/customers", json=payload)

    def update_customer(self, customer_id, payload):
        return self._request(
            "PATCH", f"/api/v1/customers/{self._id(customer_id)}", json=payload
        )

    def predictions(self, *, limit=50, offset=0):
        return self._request(
            "GET", "/api/v1/predictions", params=self._page(limit, offset)
        )

    def customer_predictions(self, customer_id, *, limit=50, offset=0):
        return self._request(
            "GET",
            f"/api/v1/customers/{self._id(customer_id)}/predictions",
            params=self._page(limit, offset),
        )

    def prediction(self, prediction_id):
        return self._request("GET", f"/api/v1/predictions/{self._id(prediction_id)}")

    def create_prediction(self, payload):
        return self._request("POST", "/api/v1/predictions", json=payload)

    def batch_predictions(self, subjects):
        if not 1 <= len(subjects) <= self.settings.batch_limit:
            raise ValueError("Batch size must be between 1 and 100")
        return self._request(
            "POST", "/api/v1/predictions/batch", json={"customers": subjects}
        )

    def explanation(self, prediction_id):
        return self._request(
            "GET", f"/api/v1/predictions/{self._id(prediction_id)}/explanation"
        )

    def create_explanation(self, prediction_id):
        return self._request(
            "POST", f"/api/v1/predictions/{self._id(prediction_id)}/explanation"
        )

    def recommendations(self, prediction_id, *, limit=50, offset=0):
        return self._request(
            "GET",
            f"/api/v1/predictions/{self._id(prediction_id)}/recommendations",
            params=self._page(limit, offset),
        )

    def create_recommendation(self, prediction_id):
        if not self.settings.enable_recommendations:
            raise DashboardAPIError(
                "Manual recommendation generation is disabled by configuration."
            )
        return self._request(
            "POST", f"/api/v1/predictions/{self._id(prediction_id)}/recommendation"
        )

    def monitoring_status(self):
        return self._request("GET", "/api/v1/monitoring/status")

    def monitoring_latest(self):
        return self._request("GET", "/api/v1/monitoring/latest")

    def monitoring_history(self, *, limit=20, offset=0):
        return self._request(
            "GET", "/api/v1/monitoring/history", params=self._page(limit, offset)
        )

"""Dashboard-only settings and secret loading."""

import os
from dataclasses import dataclass
from urllib.parse import urlparse


def _secret(name: str) -> str | None:
    value = os.getenv(name)
    if value:
        return value
    try:
        import streamlit as st

        value = st.secrets.get(name)
        return str(value) if value else None
    except (FileNotFoundError, KeyError, RuntimeError):
        return None


@dataclass(frozen=True)
class DashboardSettings:
    api_url: str = "http://127.0.0.1:8000"
    api_key: str | None = None
    timeout_seconds: float = 10.0
    page_size: int = 50
    batch_limit: int = 100
    enable_recommendations: bool = False

    @classmethod
    def load(cls) -> "DashboardSettings":
        value = _secret("DASHBOARD_ENABLE_RECOMMENDATIONS") or "false"
        if value.lower() not in {"true", "false"}:
            raise ValueError("DASHBOARD_ENABLE_RECOMMENDATIONS must be true or false")
        result = cls(
            api_url=_secret("DASHBOARD_API_URL") or "http://127.0.0.1:8000",
            api_key=_secret("DASHBOARD_API_KEY") or None,
            timeout_seconds=float(_secret("DASHBOARD_TIMEOUT_SECONDS") or 10),
            enable_recommendations=value.lower() == "true",
        )
        result.validate()
        return result

    def validate(self) -> None:
        parsed = urlparse(self.api_url)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise ValueError("DASHBOARD_API_URL must be an HTTP(S) origin")
        if parsed.path not in {"", "/"} or parsed.query or parsed.fragment:
            raise ValueError("DASHBOARD_API_URL must not include a path or query")
        if not 1 <= self.timeout_seconds <= 60:
            raise ValueError("Dashboard timeout must be between 1 and 60 seconds")
        if not 1 <= self.page_size <= 100 or not 1 <= self.batch_limit <= 100:
            raise ValueError("Dashboard limits must be between 1 and 100")

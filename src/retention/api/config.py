"""API-only settings loaded from YAML defaults and environment overrides."""

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

from retention.utils.config import load_config


def _boolean(value: str, name: str) -> bool:
    normalized = value.strip().lower()
    if normalized not in {"true", "false"}:
        raise ValueError(f"{name} must be true or false")
    return normalized == "true"


@dataclass(frozen=True)
class APISettings:
    environment: str = "development"
    host: str = "127.0.0.1"
    port: int = 8000
    api_prefix: str = "/api/v1"
    auth_required: bool = False
    api_key: str | None = None
    max_batch_size: int = 100
    default_page_size: int = 50
    max_page_size: int = 100
    max_offset: int = 10000
    request_timeout_seconds: int = 30
    max_request_bytes: int = 1_000_000
    allowed_origins: tuple[str, ...] = ("http://localhost:8501",)

    @classmethod
    def load(cls, path: str | Path = "configs/api.yaml") -> "APISettings":
        load_dotenv(override=False)
        config = load_config(path)
        origins = config.get("allowed_origins", [])
        if not isinstance(origins, list) or not all(
            isinstance(origin, str) for origin in origins
        ):
            raise ValueError("allowed_origins must be a list of origins")
        environment = os.getenv("API_ENV", config.get("environment", "development"))
        required = config.get("auth_required", False)
        if "API_AUTH_REQUIRED" in os.environ:
            required = _boolean(os.environ["API_AUTH_REQUIRED"], "API_AUTH_REQUIRED")
        if not isinstance(required, bool):
            raise ValueError("auth_required must be a boolean")
        if "API_ALLOWED_ORIGINS" in os.environ:
            origins = [
                origin.strip()
                for origin in os.environ["API_ALLOWED_ORIGINS"].split(",")
                if origin.strip()
            ]
        values = {
            "environment": environment,
            "host": os.getenv("API_HOST", config.get("host", "127.0.0.1")),
            "port": int(os.getenv("API_PORT", config.get("port", 8000))),
            "api_prefix": config.get("api_prefix", "/api/v1"),
            "auth_required": required,
            "api_key": os.getenv("API_KEY") or None,
            "max_batch_size": config.get("max_batch_size", 100),
            "default_page_size": config.get("default_page_size", 50),
            "max_page_size": config.get("max_page_size", 100),
            "max_offset": config.get("max_offset", 10000),
            "request_timeout_seconds": config.get("request_timeout_seconds", 30),
            "max_request_bytes": config.get("max_request_bytes", 1_000_000),
            "allowed_origins": tuple(origins),
        }
        settings = cls(**values)
        settings.validate()
        return settings

    @property
    def requires_api_key(self) -> bool:
        return (
            self.environment not in {"development", "test"}
            or self.auth_required
            or self.api_key is not None
        )

    def validate(self) -> None:
        if not self.environment or not self.host:
            raise ValueError("API environment and host are required")
        if not 1 <= self.port <= 65535:
            raise ValueError("API port must be between 1 and 65535")
        if not self.api_prefix.startswith("/") or self.api_prefix.endswith("/"):
            raise ValueError("api_prefix must start with / and have no trailing slash")
        if not 1 <= self.max_batch_size <= 100:
            raise ValueError("max_batch_size must be between 1 and 100")
        if not 1 <= self.default_page_size <= self.max_page_size <= 100:
            raise ValueError("Pagination limits must be between 1 and 100")
        if self.max_offset < 0:
            raise ValueError("max_offset must be nonnegative")
        if not 1 <= self.request_timeout_seconds <= 300:
            raise ValueError("request_timeout_seconds must be between 1 and 300")
        if self.max_request_bytes < 1024:
            raise ValueError("max_request_bytes must be at least 1024")
        if not self.allowed_origins or "*" in self.allowed_origins:
            raise ValueError("Configure explicit, non-wildcard CORS origins")
        if self.api_key is not None and not self.api_key.strip():
            raise ValueError("API_KEY must not be blank")
        if self.requires_api_key and self.api_key is None:
            raise ValueError("API_KEY is required when API authentication is enabled")
        if (
            self.environment not in {"development", "test"}
            and self.api_key is not None
            and len(self.api_key) < 32
        ):
            raise ValueError("Deployment API_KEY must contain at least 32 characters")

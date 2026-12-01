"""API-only settings fail-closed and local-development guardrails."""

import pytest

from retention.api.config import APISettings


def test_local_mode_can_be_explicitly_unauthenticated():
    settings = APISettings(environment="development")
    settings.validate()
    assert settings.requires_api_key is False


def test_configured_key_always_enables_authentication():
    settings = APISettings(environment="development", api_key="local-secret")
    settings.validate()
    assert settings.requires_api_key is True


def test_deployment_mode_fails_closed_without_a_key():
    with pytest.raises(ValueError, match="API_KEY is required"):
        APISettings(environment="production").validate()


def test_deployment_key_and_cors_are_restricted():
    valid = APISettings(
        environment="production",
        api_key="a" * 32,
        allowed_origins=("https://dashboard.example.test",),
    )
    valid.validate()
    with pytest.raises(ValueError, match="non-wildcard"):
        APISettings(
            environment="production",
            api_key="a" * 32,
            allowed_origins=("*",),
        ).validate()


@pytest.mark.parametrize(
    "values",
    [
        {"port": 0},
        {"api_prefix": "api/v1"},
        {"max_batch_size": 101},
        {"default_page_size": 101},
        {"max_offset": -1},
        {"request_timeout_seconds": 301},
        {"max_request_bytes": 100},
        {"allowed_origins": ()},
    ],
)
def test_invalid_api_limits_and_bind_settings_are_rejected(values):
    with pytest.raises(ValueError):
        APISettings(**values).validate()


def test_environment_boolean_parser_rejects_ambiguous_values():
    from retention.api.config import _boolean

    with pytest.raises(ValueError, match="true or false"):
        _boolean("enabled", "API_AUTH_REQUIRED")

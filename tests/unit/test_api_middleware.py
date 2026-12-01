"""Request middleware bounds bodies and applies body-read deadlines."""

import asyncio
import json

from retention.api.middleware import RequestContextMiddleware


def test_chunked_body_over_limit_is_rejected_without_invoking_app():
    async def unused_app(scope, receive, send):
        raise AssertionError("oversized request reached the application")

    messages = iter(
        (
            {"type": "http.request", "body": b"x" * 700, "more_body": True},
            {"type": "http.request", "body": b"y" * 400, "more_body": False},
        )
    )
    sent = []

    async def receive():
        return next(messages)

    async def send(message):
        sent.append(message)

    scope = {
        "type": "http",
        "method": "POST",
        "headers": [],
        "state": {},
    }
    middleware = RequestContextMiddleware(
        unused_app, max_request_bytes=1024, request_timeout_seconds=1
    )
    asyncio.run(middleware(scope, receive, send))
    assert sent[0]["status"] == 413
    body = json.loads(sent[1]["body"])
    assert body["error_code"] == "REQUEST_TOO_LARGE"
    assert body["request_id"] == scope["state"]["request_id"]


def test_slow_body_returns_correlated_timeout_response():
    async def unused_app(scope, receive, send):
        raise AssertionError("timed out request reached the application")

    async def receive():
        await asyncio.sleep(0.05)
        return {"type": "http.request", "body": b"", "more_body": False}

    sent = []

    async def send(message):
        sent.append(message)

    scope = {
        "type": "http",
        "method": "POST",
        "headers": [],
        "state": {},
    }
    middleware = RequestContextMiddleware(
        unused_app, max_request_bytes=1024, request_timeout_seconds=0.005
    )
    asyncio.run(middleware(scope, receive, send))
    assert sent[0]["status"] == 408
    body = json.loads(sent[1]["body"])
    assert body["error_code"] == "REQUEST_TIMEOUT"
    assert body["request_id"] == scope["state"]["request_id"]

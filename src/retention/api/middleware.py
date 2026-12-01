"""Request IDs, bounded request bodies, and payload-free request logging."""

import asyncio
import re
import time
from uuid import uuid4

from starlette.responses import JSONResponse

from retention.monitoring.operational import record_request
from retention.utils.logger import get_logger

logger = get_logger(__name__)
_REQUEST_ID = re.compile(r"^[A-Za-z0-9._-]{1,128}$")


class RequestContextMiddleware:
    def __init__(self, app, *, max_request_bytes: int, request_timeout_seconds: int):
        self.app = app
        self.max_request_bytes = max_request_bytes
        self.request_timeout_seconds = request_timeout_seconds

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        headers = dict(scope.get("headers", ()))
        supplied = headers.get(b"x-request-id", b"").decode("ascii", errors="ignore")
        request_id = supplied if _REQUEST_ID.fullmatch(supplied) else str(uuid4())
        scope.setdefault("state", {})["request_id"] = request_id
        started = time.perf_counter()
        content_length = headers.get(b"content-length")
        if content_length is not None:
            try:
                too_large = int(content_length) > self.max_request_bytes
            except ValueError:
                too_large = True
            if too_large:
                response = JSONResponse(
                    status_code=413,
                    content={
                        "error_code": "REQUEST_TOO_LARGE",
                        "message": "Request body exceeds the configured limit",
                        "request_id": request_id,
                    },
                    headers={"X-Request-ID": request_id},
                )
                await response(scope, receive, send)
                self._log(scope, request_id, started, 413)
                return

        messages = []
        total_size = 0
        deadline = asyncio.get_running_loop().time() + self.request_timeout_seconds
        while True:
            remaining = deadline - asyncio.get_running_loop().time()
            try:
                message = await asyncio.wait_for(receive(), timeout=remaining)
            except TimeoutError:
                response = JSONResponse(
                    status_code=408,
                    content={
                        "error_code": "REQUEST_TIMEOUT",
                        "message": "Request body was not received before the timeout",
                        "request_id": request_id,
                    },
                    headers={"X-Request-ID": request_id},
                )
                await response(scope, receive, send)
                self._log(scope, request_id, started, 408)
                return
            messages.append(message)
            if message["type"] == "http.request":
                total_size += len(message.get("body", b""))
                if total_size > self.max_request_bytes:
                    response = JSONResponse(
                        status_code=413,
                        content={
                            "error_code": "REQUEST_TOO_LARGE",
                            "message": "Request body exceeds the configured limit",
                            "request_id": request_id,
                        },
                        headers={"X-Request-ID": request_id},
                    )
                    await response(scope, receive, send)
                    self._log(scope, request_id, started, 413)
                    return
                if not message.get("more_body", False):
                    break
            elif message["type"] == "http.disconnect":
                break

        async def replay_receive():
            if messages:
                return messages.pop(0)
            return await receive()

        status_code = 500

        async def capture_send(message):
            nonlocal status_code
            if message["type"] == "http.response.start":
                status_code = message["status"]
                response_headers = list(message.get("headers", ()))
                response_headers.append((b"x-request-id", request_id.encode("ascii")))
                message["headers"] = response_headers
            await send(message)

        try:
            await self.app(scope, replay_receive, capture_send)
        finally:
            self._log(scope, request_id, started, status_code)

    @staticmethod
    def _log(scope, request_id: str, started: float, status_code: int) -> None:
        duration_ms = (time.perf_counter() - started) * 1000
        record_request(
            scope.get("path", ""),
            status_code,
            duration_ms,
            method=scope.get("method", "GET"),
        )
        logger.info(
            "request_id=%s method=%s status=%s duration_ms=%.3f",
            request_id,
            scope.get("method", "unknown"),
            status_code,
            duration_ms,
        )

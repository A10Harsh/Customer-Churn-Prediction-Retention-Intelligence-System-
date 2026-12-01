"""Run the API with its configured local/deployment bind settings."""

import uvicorn

from retention.api.config import APISettings


def main() -> None:
    settings = APISettings.load()
    uvicorn.run(
        "retention.api.app:app",
        host=settings.host,
        port=settings.port,
        timeout_keep_alive=settings.request_timeout_seconds,
    )


if __name__ == "__main__":
    main()

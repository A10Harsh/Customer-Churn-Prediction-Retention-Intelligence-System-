"""Exercise API startup and reads in an image with monitoring engines absent."""

import asyncio
import importlib.util
import sys

import httpx

from retention.api.app import create_app


async def main():
    absent = ("evidently", "plotly", "statsmodels", "matplotlib", "pyarrow", "mlflow")
    for name in absent:
        assert importlib.util.find_spec(name) is None, f"Unexpected API package: {name}"
    app = create_app()
    async with app.router.lifespan_context(app):
        assert all(name not in sys.modules for name in absent)
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://test"
        ) as client:
            assert (await client.get("/health/live")).status_code == 200
            assert (await client.get("/health/ready")).status_code == 200
            headers = {"X-API-Key": app.state.settings.api_key}
            response = await client.get("/api/v1/monitoring/latest", headers=headers)
            assert response.status_code == 200
            assert "available" in response.json()
    print("API startup, health, and report reads pass without monitoring engines")


if __name__ == "__main__":
    asyncio.run(main())

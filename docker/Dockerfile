# syntax=docker/dockerfile:1
FROM python:3.11.14-slim-bookworm@sha256:65a93d69fa75478d554f4ad27c85c1e69fa184956261b4301ebaf6dbb0a3543d AS base
ARG VCS_REF=unknown
ARG SOURCE_REPOSITORY=local/customer-retention-intelligence
ARG VERSION=0.1.0
LABEL org.opencontainers.image.source="https://github.com/${SOURCE_REPOSITORY}" \
      org.opencontainers.image.revision="$VCS_REF" \
      org.opencontainers.image.version="$VERSION"
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PIP_DISABLE_PIP_VERSION_CHECK=1 \
    DO_NOT_TRACK=true ITERATIVE_DO_NOT_TRACK=1 MLFLOW_DISABLE_TELEMETRY=true
# Keep system pip for `pip --python /opt/venv check`; omit wheel/build backends.
RUN python -m pip uninstall -y setuptools wheel && \
    groupadd --gid 10001 appuser && useradd --uid 10001 --gid 10001 --create-home appuser

FROM base AS builder
WORKDIR /build
ENV PIP_DEFAULT_TIMEOUT=120 PIP_RETRIES=5
RUN python -m venv --without-pip /opt/venv
COPY requirements-lock.txt ./
COPY scripts/check_deps_consistency.py scripts/check_container_deps.py ./scripts/

FROM builder AS model-deps
COPY docker/requirements-model.txt docker/requirements-xgboost-cpu.txt ./docker/
RUN --mount=type=cache,target=/root/.cache/pip,sharing=locked pip --python /opt/venv install --no-compile --only-binary=:all: \
    -c requirements-lock.txt -r docker/requirements-model.txt && \
    pip --python /opt/venv install --no-compile --no-deps \
    --only-binary=:all: --require-hashes -r docker/requirements-xgboost-cpu.txt

FROM model-deps AS api-deps
COPY docker/requirements-api.txt ./docker/
RUN --mount=type=cache,target=/root/.cache/pip,sharing=locked pip --python /opt/venv install --no-compile --only-binary=:all: \
    -c requirements-lock.txt -r docker/requirements-api.txt && \
    pip --python /opt/venv check && \
    /opt/venv/bin/python scripts/check_container_deps.py --installed api

# Compile the measured high-cost SciPy imports without restoring all bytecode.
RUN /opt/venv/bin/python -m compileall -q -x '/tests/' /opt/venv/lib/python3.11/site-packages/scipy

FROM api-deps AS api-code
COPY src /app/src
RUN /opt/venv/bin/python -m compileall -q /app/src

FROM model-deps AS monitoring-deps
COPY docker/requirements-monitoring.txt ./docker/
RUN --mount=type=cache,target=/root/.cache/pip,sharing=locked pip --python /opt/venv install --no-compile --only-binary=:all: \
    -c requirements-lock.txt -r docker/requirements-monitoring.txt && \
    pip --python /opt/venv check && \
    /opt/venv/bin/python scripts/check_container_deps.py --installed monitoring

FROM builder AS dashboard-deps
COPY docker/requirements-dashboard.txt ./docker/
RUN --mount=type=cache,target=/root/.cache/pip,sharing=locked pip --python /opt/venv install --no-compile --only-binary=:all: \
    -c requirements-lock.txt -r docker/requirements-dashboard.txt && \
    pip --python /opt/venv check && \
    /opt/venv/bin/python scripts/check_container_deps.py --installed dashboard

FROM base AS runtime
ENV VIRTUAL_ENV=/opt/venv PATH="/opt/venv/bin:$PATH" HOME=/home/appuser
WORKDIR /app
USER appuser

FROM runtime AS model-runtime
USER root
RUN apt-get update && apt-get install --no-install-recommends -y libgomp1 && \
    rm -rf /var/lib/apt/lists/* && \
    mkdir -p /app/artifacts/final_model /app/data/processed /app/reports/generated/monitoring /app/mlruns && \
    chown -R appuser:appuser /app
ENV PYTHONPATH=/app/src
USER appuser

FROM model-runtime AS api
LABEL org.opencontainers.image.title="Customer Retention Intelligence API"
COPY --from=api-deps /opt/venv /opt/venv
COPY --from=api-code --chown=appuser:appuser /app/src ./src
COPY --chown=appuser:appuser alembic.ini params.yaml ./
COPY --chown=appuser:appuser migrations ./migrations
COPY --chown=appuser:appuser configs ./configs
COPY --chown=appuser:appuser scripts/container_migrate.py scripts/container_runtime_check.py ./scripts/
EXPOSE 8000
CMD ["uvicorn", "retention.api.app:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]

FROM model-runtime AS monitoring
LABEL org.opencontainers.image.title="Customer Retention Intelligence Monitoring"
COPY --from=monitoring-deps /opt/venv /opt/venv
COPY --chown=appuser:appuser src ./src
COPY --chown=appuser:appuser params.yaml ./
COPY --chown=appuser:appuser configs ./configs
CMD ["python", "-m", "retention.monitoring"]

FROM runtime AS dashboard
LABEL org.opencontainers.image.title="Customer Retention Intelligence Dashboard"
COPY --from=dashboard-deps /opt/venv /opt/venv
COPY --chown=appuser:appuser app ./app
EXPOSE 8501
CMD ["streamlit", "run", "app/streamlit_app.py", "--server.address", "0.0.0.0", \
     "--server.port", "8501", "--server.headless", "true", "--logger.hideWelcomeMessage", "true"]

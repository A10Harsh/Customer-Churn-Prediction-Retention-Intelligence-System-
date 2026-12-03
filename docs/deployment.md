# Phase 13: local containers and CI

## Prerequisites and trusted artifacts

Docker Engine with Compose and Buildx, an accessible package registry, and a
local Python 3.11 environment are required. The default Compose stack uses PostgreSQL
16.16, a one-shot Alembic migration, FastAPI, and Streamlit. Monitoring execution
is an optional profile with its own image and dependency closure. It does not use
Gemini, retrain the model, or read held-out observations. Docker images are
**artifact-free**. They include application code, configuration, and migrations
but no model, development/held-out dataset, customer records, or `.env`.

Before `docker compose up`, provision the trusted DVC-produced
`artifacts/final_model/predictor.joblib` and
`artifacts/final_model/readiness.json` locally. A trusted local DVC cache can
restore these specific outputs with `dvc checkout` (do not check out held-out
outputs). Alternatively copy them from an explicitly approved private artifact
store. Verify the model SHA256 against `readiness.json` before use. The API
checks this fingerprint again at startup. Never deserialize a joblib file from
an untrusted source. No DVC remote is configured in this repository, so a new
machine needs an approved artifact distribution channel before deployment.

For a manual monitoring run, also provision the **development** partition at
`data/processed/development.parquet`. Its SHA256 must match `readiness.json`.
It is mounted only for that manual run and is never copied into either image.
No held-out data mount is needed.

## Local Compose operation

Create `.env` from `.env.example` and replace the three `COMPOSE_*` secrets with
strong distinct values. Passwords in the Compose URL format must be URL-safe;
use unreserved letters, digits, hyphens, underscores, periods, or tildes.
`COMPOSE_API_KEY` must be at least 32 characters. Keep `.env` private. The
container application URLs are independent of the host `DATABASE_URL` in the
same file.

```bash
python scripts/verify_ci_artifacts.py --model-only
COMPOSE_DB_ADMIN_PASSWORD=... COMPOSE_DB_APP_PASSWORD=... COMPOSE_API_KEY=... \
  docker compose -p retention-local up -d --build --wait
```

When `.env` contains those values, the environment prefix is unnecessary.
FastAPI is at `http://127.0.0.1:8000/docs`; Streamlit is at
`http://127.0.0.1:8501`. Set `API_HOST_PORT` and `DASHBOARD_HOST_PORT` to change
host ports; container service ports remain 8000 and 8501. The dashboard calls
`http://api:8000`, and the backend calls `db:5432`. PostgreSQL has no host port
mapping and initializes host and local connections with SCRAM password authentication. Both published ports bind only to host loopback.

```bash
docker compose -p retention-local ps
docker compose -p retention-local logs --tail=100 api dashboard migrate
docker compose -p retention-local down
```

`down` preserves the named PostgreSQL, monitoring report, and MLflow volumes.
Never use `down --volumes` on a project containing records you intend to keep.
The migration service is idempotent: it creates or updates a dedicated
`retention_app` login, runs the existing Alembic history to
`0003_recommendations`, and grants DML/sequence access. `retention_migrator`
owns the schema and is not used by the API. Database backup and restore remain
operator responsibilities; keep backups encrypted and access controlled. The
host PostgreSQL database is never imported or changed by Compose.

To create a monitoring report manually, with a verified development file:

```bash
docker compose -p retention-local --profile monitoring build monitoring
docker compose -p retention-local --profile monitoring run --rm --no-deps monitoring
```

`MONITORING_REFERENCE_PATH` can select an approved development Parquet file;
the default is `./data/processed/development.parquet`. This bind mount is
read-only and Compose fails if it is missing. The default application starts
without that file or the monitoring image. Do not enable the profile during
ordinary `up`; the explicit `run` command performs one bounded report job.

Reports and MLflow runs persist in named volumes. The API shares the reports
volume for request metrics and sanitized report reads, and has no MLflow volume
or monitoring engine installed. MLflow uses a local SQLite tracking database
inside the monitoring service's volume, with no separate MLflow server. Set
`MONITORING_MLFLOW_TRACKING_URI` only when an alternative trusted store is approved.
The API serves the sanitized
real report from the shared monitoring volume. The monitoring CLI is not run by
health checks or on a schedule. If the reference is absent, the API and
dashboard still start; monitoring can be run later.

## CI and image delivery

`.github/workflows/ci.yml` runs artifact-independent Ruff, formatting, shell,
Compose, pip, and portable dependency-manifest checks on pull requests and main
pushes. On trusted main pushes or manual runs, a separate job requires a
self-hosted Linux amd64 runner labelled `retention-artifacts`. That runner must
provide approved paths through repository variables `TRUSTED_MODEL_DIR`,
`TRUSTED_DEVELOPMENT_PARQUET`, `TRUSTED_SELECTION_JSON`, and
`TRUSTED_OOF_CSV`. The job fails if any is absent, verifies both SHA256 values,
runs Alembic on a separate CI database, and runs the full test suite against an
isolated PostgreSQL service with an 85% coverage floor. It does not check out
held-out observations. The portable manifest check validates lock pins across
platforms; the existing strict checker remains for the local frozen DVC
platform.

One `docker/Dockerfile` provides named `api`, `dashboard`, and `monitoring`
targets with shared base and scientific dependency builder stages. Direct roots
are in `docker/requirements-*.txt`; all transitive versions are constrained by
the existing lock. `scripts/check_container_deps.py` reuses the DVC dependency
checker to validate root pins and the exact installed closure at build time.
Application source is copied after dependency installation and loaded through
`PYTHONPATH`; it does not install the project's broader development dependency
set. BuildKit's pip download cache is separate from image layers, and installs
use `--no-compile`. Runtime stages omit setuptools, wheel, compilers and caches;
system pip is retained for `pip --python /opt/venv check`.

`.github/workflows/images.yml` builds and smoke tests all three images on the trusted
runner, then publishes **artifact-free** Linux amd64 images to GHCR only after a
successful trusted push to `main` or a `v*` tag. It uses a unique temporary
Compose project, synthetic customer/prediction/batch/SHAP requests, and a
manual monitoring run over 2,004 synthetic customers. It also verifies API
startup, readiness and report retrieval with Evidently and other monitoring
engines absent. The temporary Compose volumes are deleted only for that
unique verification project. Publish uses only the workflow's scoped
`GITHUB_TOKEN`; tags include the immutable commit SHA and, for release tags,
the release name. GitHub secrets `COMPOSE_DB_ADMIN_PASSWORD`,
`COMPOSE_DB_APP_PASSWORD`, and `COMPOSE_API_KEY` are required for the smoke job.
No images are published from pull requests. There is no cloud deployment.

## Platform and security limits

The selected Python and PostgreSQL tags publish both Linux arm64 and amd64
manifests. Local Apple Silicon uses Linux arm64. GitHub delivery targets amd64;
that build and workflow execution still require a configured trusted runner.
The images run as UID 10001, and Compose uses an init process and bounded health
checks. The backend installs `libgomp1` and the SHA256-pinned XGBoost 3.2.0 CPU wheel for the frozen CPU inference runtime. Frozen
model artifacts are mounted read-only. Dashboard images contain no database or
model code. This is a local stack: TLS termination, external access controls,
secret manager integration, vulnerability remediation, managed backup policy,
and cloud rollout belong to Phase 14.

If startup fails, inspect `docker compose ps`, migration logs, health status,
artifact SHA256, credentials, and host port conflicts. Avoid `docker compose
config` without `--quiet` in logs because its rendered output includes runtime
secret values. The application can run without Gemini credentials.

A local Docker Scout CVE scan was not completed because it would send private image metadata to an external service; use an approved scanner or explicitly authorize that egress before relying on a vulnerability report. `pip check` and local image-content inspections are narrower checks and do not establish CVE safety.

## Phase 13B image and resource audit

This section records the Phase 13B baseline; Phase 13C findings below supersede
the combined backend/monitoring packaging and the monitoring limitation.

The backend now installs `mlflow-skinny==3.18.0` from the existing lock instead
of full `mlflow==3.18.0`. Monitoring uses MLflow's tracking API to create a local
SQLite experiment, log metrics and report artifacts, and read runs. Those calls
passed with the Skinny distribution, including a run read after a Compose
restart. This removes the full distribution and 30 packages used only by its
server, UI, or model registry dependencies: aiohappyeyeballs, aiohttp,
aiosignal, attrs, blinker, contourpy, cycler, docker, Flask, flask-cors,
fonttools, frozenlist, graphene, graphql-core, graphql-relay, gunicorn, huey,
itsdangerous, Jinja2, kiwisolver, matplotlib, mlflow-tracing, pillow,
prettytable, propcache, pyparsing, skops, wcwidth, Werkzeug, and yarl.
`mlflow-skinny` remains at 3.18.0. No frozen ML package version changed.

Other large packages have runtime consumers: Evidently requires Plotly and
Statsmodels for monitoring; the development reference Parquet read/write
requires PyArrow; SHAP requires Numba and llvmlite; inference uses NumPy,
Pandas, SciPy, and scikit-learn. The dashboard directly renders Plotly charts,
and Streamlit requires PyArrow for its data interchange. Matplotlib is used by
training and global explanation code but is not needed by the container API;
removing full MLflow eliminated it from that image. Image builds use binary
wheels, `--no-cache-dir`, a separate builder stage, and `.dockerignore`.
Pip and setuptools remain in the virtual environments for package diagnostics;
removing them would require extra runtime validation for a small additional
benefit. No package files were deleted manually.

Measurements below came from Docker Engine 29.2.1/Compose 5.0.2 on a Docker
Desktop Linux arm64 VM with 8 CPUs and 7.65 GiB assigned RAM, on Apple Silicon.
Both images use Python 3.11.14; the isolated database used PostgreSQL 16.16.
Each image was built locally. Fresh Compose startups used `up -d --wait` with
new volumes. The synthetic workload contained 1,000 single predictions, 80
batches of 25 predictions, 1,000 SHAP explanations, and one 300-row synthetic
monitoring run. Docker stats was polled during each stage; because each
`--no-stream` call took about two seconds, the values are **sampled maxima**,
not process peaks. CPU values are Docker percentages and can exceed 100% when
more than one core is used. Measurements are local observations, not production
capacity guarantees.

| Measure | Before | After | Change |
| --- | ---: | ---: | ---: |
| Backend local disk usage (`docker image ls`) | 2.35 GB | 2.12 GB | 9.8% lower |
| Backend compressed content (`docker image inspect .Size`) | 478.1 MB | 429.3 MB | 10.2% lower |
| Backend virtual environment layer | 1.69 GB | 1.52 GB | 10.1% lower |
| Dashboard local disk usage | 1.12 GB | 1.12 GB | unchanged |
| Dashboard compressed content | 215.1 MB | 215.1 MB | unchanged |
| Fresh Compose startup to all healthy | 18.86 s | 19.20 s | within run variation |
| Median single-prediction latency (1,000 requests) | 9.2 ms | 9.0 ms | within run variation |

| Stage | API RAM before / after | Dashboard RAM before / after | DB RAM before / after | API sampled CPU before / after |
| --- | ---: | ---: | ---: | ---: |
| Idle | 231.7 / 205.4 MiB | 58.3 / 56.8 MiB | 33.6 / 30.7 MiB | 14.2 / 9.7% |
| Single predictions | 233.4 / 207.8 MiB | 58.3 / 56.7 MiB | 34.4 / 33.6 MiB | 83.6 / 84.0% |
| Batch predictions | 233.3 / 208.7 MiB | 58.3 / 56.5 MiB | 36.5 / 36.6 MiB | 79.8 / 80.5% |
| SHAP explanations | 236.6 / 211.1 MiB | 58.3 / 67.8 MiB | 44.6 / 46.7 MiB | 97.4 / 96.0% |
| Synthetic monitoring | 248.5 / 210.7 MiB | 70.8 / 56.5 MiB | 45.0 / 47.9 MiB | 14.0 / 14.1% |

The separate one-shot monitoring container sampled 287.6 MiB before and
365.1 MiB after, with 101.6% and 115.9% sampled CPU respectively. Its
5–6-second run yielded only three or four memory samples, so this does not
establish a change in monitoring peak RAM. The optimized stack's observed idle
container RAM sum was about 293 MiB; the sum of sampled stage maxima during
monitoring was about 680 MiB across PostgreSQL, API, dashboard, and the
one-shot process. Allow additional headroom for unsampled peaks, the Docker
engine, and database growth before sizing a deployment.

The optimized images passed the existing 265-test suite at 85% branch coverage,
container smoke checks, a normal report with local SQLite MLflow logging,
and a graceful restart that preserved revision `0003_recommendations` plus all
synthetic rows. The normal report was served by `/api/v1/monitoring/latest`.
An existing limitation was reproduced with **both** baseline and optimized
images: when monitoring attempted Evidently drift analysis over 2,004 synthetic
customers, `numpy.isinf` raised `TypeError` on a current-data column. The
small-sample normal report path and synthetic demo path work. This data-type
issue requires separate monitoring work before relying on large-volume
production reports; Phase 14 also still requires approved artifact delivery,
security review, and deployment controls.

## Phase 13C results and decision gates

The monitoring collector now converts validated numeric columns to pandas
numeric arrays. Validation intentionally returns `Decimal` charges; passing
those object columns to Evidently caused the `numpy.isinf` failure. The fix
changes only the monitoring frame, preserving snapshots, parameters and scores.
A regression test covers 2,004 snapshots. The normal container CLI also processed
2,004 persisted synthetic customers, tested all 19 features, produced JSON/HTML,
and logged an MLflow run. Its `CRITICAL` state reflects the deliberately
unrepresentative synthetic cohort. This resolves the Phase 13B limitation above.

The [size audit](container-size-audit.md) contains ranked candidates, top-40
inventories, binary/static assets, technique attribution and raw layer evidence.
Measurements were captured on 2026-12-02; persistence was rechecked on 2026-12-03.
Environment: Docker Desktop Linux arm64, Engine 29.2.1, Compose 5.0.2, 8 CPUs,
7.65 GiB VM RAM, Python 3.11.14 and PostgreSQL 16.16. No amd64 runtime run or
GitHub Actions execution was performed locally.

| Image | Before local disk / compressed | Final local disk / compressed | Reduction |
| --- | ---: | ---: | ---: |
| API | 2.12 GB / 429.3 MB | 1.02 GB / 219.2 MB | 51.9% / 48.9% |
| Dashboard | 1.12 GB / 215.1 MB | 867 MB / 174.4 MB | 22.6% / 18.9% |
| Monitoring CLI | Used combined 2.12 GB / 429.3 MB image | 1.28 GB / 253.5 MB | Optional image; no default running service |

The matched workload used fresh isolated database volumes, three smoke-test
customers, 1,000 single predictions, 80 batches of 25 predictions, 1,000 SHAP
explanations and a 300-row synthetic monitoring demo. All 3,000 probabilities
were bit-identical before and after. No frozen dependency version or CPU
XGBoost variant changed. Normal monitoring over the resulting 2,004 customers
was verified separately.

Fresh startup to healthy took 19.06 seconds before and 26.22 seconds after.
Median prediction latency across 1,000 requests was 11.0 ms before and 9.7 ms
after. Omitting bytecode increases cold import work. These single local runs
are not statistically established performance improvements or production guarantees.

| Workload | API sampled MiB before / after | API CPU before / after | Dashboard MiB before / after | PostgreSQL MiB before / after |
| --- | ---: | ---: | ---: | ---: |
| Idle | 205.3 / 315.6 | 13.9 / 13.2% | 56.6 / 57.6 | 31.4 / 31.0 |
| Single prediction | 207.9 / 318.2 | 95.5 / 94.8% | 56.5 / 57.6 | 34.6 / 33.9 |
| Batch prediction | 208.5 / 318.3 | 96.4 / 84.6% | 56.5 / 57.6 | 36.5 / 35.9 |
| SHAP | 220.7 / 320.8 | 99.5 / 97.1% | 66.2 / 57.7 | 48.0 / 46.2 |
| Monitoring demo | 209.6 / 332.2 | 84.7 / 83.0% | 56.5 / 66.4 | 48.3 / 47.0 |

The separate monitoring process sampled 356.6 MiB / 231.8% CPU before and
332.6 MiB / 160.8% CPU after. Docker stats streamed throughout each stage;
refresh observations are in the [before](container-audit/before-resources.json)
and [after](container-audit/after-resources.json) evidence. These are sampled
maxima, may repeat a CPU window, and are not process peaks. CPU can exceed 100%
when multiple cores are used; health probes can appear in idle CPU samples.
Dashboard samples cover the idle server; the actual UI entrypoint was also
executed with Streamlit AppTest in both images.

The higher API Docker reading needs care: a later cgroup snapshot contained
122.2 MiB of active file cache. Matched fresh API lifespan probes showed process
RSS of 316.3 MiB before and 284.3 MiB after, with anonymous cgroup memory of
190.2 and 184.3 MiB. Cache state and file-backed memory charging prevent an
aggregate RAM reduction claim. Dashboard AppTest RSS was 163.3 MiB before and
168.9 MiB after. Restoring API bytecode lowered RSS only to 281.1 MiB (under 5%)
while increasing the image to 1.26 GB, so that alternative was rejected.

The normal 2,004-customer monitoring job recorded a kernel cgroup memory peak
of 366,264,320 bytes (349.3 MiB), including charged file cache. The final demo's
sum of per-container sampled maxima was about 778 MiB; those maxima need not
be simultaneous. The final idle sample sum was about 404 MiB. These observed
demands exclude Docker/OS overhead and do not establish a safe minimum memory
limit. Concurrent UI sessions, bursts and memory limits need further testing
before choosing a low-cost host.

Validation passed: 266 local tests at 85% branch coverage, Ruff, formatting,
pip checks in all images, locked service closures, non-root execution, absence
of compilers/build backends/caches, artifact SHA256, DVC status, API isolation,
Swagger/Streamlit, customer/prediction flows, SHAP, report reads and MLflow
persistence. A graceful restart preserved revision `0003_recommendations`,
2,007 synthetic customers, 3,006 predictions and 1,002 explanations. The default
stack also started with the optional reference absent. Temporary verification
resources were removed.

Phase 13C is ready for Phase 14 planning. Public cloud rollout still requires
approved artifact distribution, actual amd64/CI execution, approved security
review, TLS/access controls, backups and capacity validation. No cloud resources,
registry publication, external security scan, Git commit or push were performed.

## Phase 13D results

Local verification completed on Apple M2 / macOS 27.2, Docker 29.2.1,
Linux arm64 VM with 8 CPUs and 8,217,341,952 bytes RAM. Native performance and
emulated amd64 correctness are reported separately. The
[image audit](container-size-audit.md#phase-13d-results) contains attribution,
per-layer inventories and decision gates. Raw measurements and methods are in
[container-audit](container-audit/).

The retained Dockerfile changes pin the Python multi-platform base digest,
precompile SciPy runtime modules and application code in builder stages, and
suppress Streamlit's welcome-banner external-IP lookup. No dependencies or
features were removed in Phase 13D. The dashboard's existing 41-package locked
closure contains no backend ML or monitoring dependencies; no safe further
slimming exceeded the 5% gate. No GenAI implementation or frozen version changed.

### Startup and size

Cold means new containers and PostgreSQL volumes, with images already present;
page caches were not flushed. Stack ready means `compose up -d --wait` returned;
HTTP readiness was polled separately. Ten runs per version, with unchanged
five-second Compose health intervals, produced the following native results.

| Phase (seconds; median [min–max]) | Phase 13C image | Phase 13D image |
| --- | ---: | ---: |
| Stack ready, n=10 | 52.90 [52.34–53.47] | 19.43 [19.29–20.45] |
| First API HTTP 200, n=10 | 12.81 [12.01–13.51] | 11.90 [11.55–13.47] |
| First dashboard health 200, n=10 | 47.63 [47.00–48.30] | 14.78 [14.63–16.12] |
| DB start → migration start, n=10 | 5.61 [5.61–5.69] | 5.60 [5.59–5.68] |
| Migration duration, n=10 | 2.14 [1.97–3.05] | 2.03 [1.93–2.90] |
| DB start → API start, n=10 | 8.24 [7.72–8.87] | 7.75 [7.70–8.72] |
| API module imports, n=5 | 3.8391 [3.7435–4.4398] | 2.9987 [2.9606–3.1578] |
| Frozen model load, n=5 | 0.0461 [0.0400–0.0662] | 0.0395 [0.0374–0.0434] |
| Explanation construction, n=5 | 0.0287 [0.0240–0.0326] | 0.0242 [0.0241–0.0271] |
| Explicit provenance check, n=5 | 0.0008 [0.0008–0.0008] | 0.0007 [0.0007–0.0009] |

The 52.90 → 19.43 second stack median is a 63.3% reduction. Missing bytecode
and non-writable site-packages are confirmed; explicit compilation avoids
recurring compilation for the selected modules. The larger present-day delay
was Streamlit's network lookup while printing its welcome URL. SHAP remains
initialized before readiness; no initialization was moved to the first request.
Migration ordering is unchanged. Cache effects remain uncontrolled and cannot
be excluded as contributors to variation. The unavailable pre-13C image prevents
a ten-run reproduction of the historical 19.1-second observation; its exact
19.1 → 26.2 second historical delta is not claimed to be fully attributed.

| Image | arm64 before disk / compressed layers | arm64 after disk / compressed layers | amd64 after disk / compressed layers |
| --- | ---: | ---: | ---: |
| API | 1.02 GB / 219.20 MB | 1.04 GB / 224.35 MB | 1.01 GB / 229.75 MB |
| Dashboard | 867 MB / 174.40 MB | 867 MB / 174.40 MB | 859 MB / 179.19 MB |
| Monitoring | 1.28 GB / 253.44 MB | 1.28 GB / 253.44 MB | 1.25 GB / 260.05 MB |

Disk values are display-rounded Docker Desktop measurements. Compressed values
sum OCI layer descriptors, excluding manifests/configuration; API growth is
2.35%, within the 5% gate. Full bytecode restoration remains rejected because
the earlier control grew to 1.26 GB / 273.2 MB. Arbitrary binary/asset deletion
and dependency removal based on size alone were rejected.

All targets share six base layers within each architecture: 47.34 MB compressed
on arm64 and 47.69 MB on amd64. The native always-running API + dashboard +
PostgreSQL union is 510.70 MB of compressed layers, deduplicated by digest.
Unpacked layer histories imply roughly 1.85 GB additionally, or approximately
2.36 GB combined content/unpacked storage, excluding writable volumes, build
cache and Docker overhead. This latter figure is an estimate from rounded layer
sizes, not a measured filesystem reservation. Pulling both PostgreSQL platforms
makes its multi-platform local tag show both; use platform-specific descriptors
rather than that aggregate display for deployment comparison.

Architecture closures contain identical versions and distribution names:
77 API, 41 dashboard and 109 monitoring distributions, with no CUDA/NVIDIA/NCCL
packages. Binary wheel and base-layer differences explain the size differences.
Both architectures use the existing pinned CPU XGBoost 3.2.0 distribution.

### Native memory and latency

The final API sampler used five fresh API containers per version and a fresh
synthetic database for each version. Each repetition ran idle, 20 single
predictions, five batches of 100 customers, one first SHAP explanation, then ten
warm explanations for newly created predictions. Docker stats output was
captured at approximately 0.5-second intervals using the same sampler for both
versions. Initial attempts that dropped ANSI-prefixed stats lines are retained
as diagnostics; only `resources-*-v2.json` supplies the tables below.

Cgroup `memory.peak` is the kernel high-water mark since container creation,
**cumulative across the ordered stages**, not an isolated peak for each stage.
`memory.current` and server RSS are stage-end observations. Counter collection
uses a small in-container Python probe, included in cgroup accounting. Docker
working-set maxima and CPU maxima are periodic samples, not instantaneous peaks;
short bursts can fall between samples. CPU 100% represents one core. Shared file
pages and uncontrolled cache ownership explain why RSS can exceed cgroup values.
No production memory guarantee or RAM reduction is established.

| Version / workload | Cgroup current MiB | Cumulative cgroup peak MiB | API RSS MiB |
| --- | ---: | ---: | ---: |
| Before / Idle | 204.9 [204.8–206.5] | 210.4 [210.0–212.4] | 293.9 [293.7–295.7] |
| Before / Single ×20 | 207.6 [207.4–208.9] | 210.4 [210.0–212.4] | 298.4 [298.2–300.2] |
| Before / Batch100 ×5 | 209.2 [208.9–210.6] | 215.2 [214.3–216.2] | 299.9 [299.8–301.7] |
| Before / First SHAP | 209.7 [208.7–210.8] | 215.2 [214.3–216.3] | 300.4 [300.2–302.2] |
| Before / Warm SHAP ×10 | 209.0 [208.7–210.6] | 215.2 [214.3–216.3] | 300.4 [300.2–302.2] |
| After / Idle | 205.4 [205.2–207.8] | 211.4 [210.5–213.6] | 294.1 [294.0–295.9] |
| After / Single ×20 | 207.6 [207.1–208.9] | 211.4 [210.5–213.6] | 298.0 [297.9–299.8] |
| After / Batch100 ×5 | 209.2 [208.8–210.9] | 215.0 [214.6–216.5] | 299.5 [299.5–301.4] |
| After / First SHAP | 209.4 [208.8–210.9] | 215.0 [214.9–216.5] | 300.0 [300.0–301.9] |
| After / Warm SHAP ×10 | 209.3 [208.6–210.7] | 215.0 [214.9–216.5] | 300.0 [300.0–301.9] |

All table entries are median [min–max] across five repetitions.

| Version / workload | Sampled working-set maximum MiB | Sampled CPU maximum % |
| --- | ---: | ---: |
| Before / Idle | 196.2 [196.1–198.0] | 14.2 [12.2–14.6] |
| Before / Single ×20 | 199.8 [199.2–201.1] | 29.6 [28.4–33.2] |
| Before / Batch100 ×5 | 200.8 [200.3–202.5] | 77.6 [76.3–80.6] |
| Before / First SHAP | 202.8 [200.4–211.1] | 12.3 [8.8–15.0] |
| Before / Warm SHAP ×10 | 201.2 [200.4–202.5] | 23.8 [23.4–45.2] |
| After / Idle | 196.9 [196.8–198.7] | 14.5 [12.6–15.3] |
| After / Single ×20 | 199.5 [199.2–201.3] | 37.2 [29.5–38.5] |
| After / Batch100 ×5 | 201.2 [200.9–202.9] | 78.0 [76.4–80.2] |
| After / First SHAP | 210.5 [200.9–214.1] | 11.6 [10.6–13.7] |
| After / Warm SHAP ×10 | 201.6 [200.7–202.6] | 25.3 [24.2–39.9] |

| HTTP workload | Samples per version | Before ms | After ms |
| --- | ---: | ---: | ---: |
| First prediction after startup | 5 | 62.10 [57.20–71.20] | 61.00 [57.90–68.40] |
| Subsequent predictions within bursts | 95 | 10.00 [8.70–21.40] | 10.50 [9.00–23.90] |
| Batch of 100 | 25 | 145.10 [133.70–160.00] | 148.00 [135.30–159.50] |
| First SHAP | 5 | 20.70 [17.70–23.00] | 20.70 [17.70–23.20] |
| Warm SHAP | 50 | 10.80 [9.40–38.50] | 11.50 [10.00–38.70] |
| Separate warmed prediction sequence | 100 | 13.25 [8.80–96.80] | 10.30 [8.80–30.60] |

These are loopback HTTP observations on the native VM. The differing warmed
sequences do not establish a stable inference speedup; the within-burst results
and unchanged prediction code support treating small differences as variation.

### Separate dashboard measurements

Five fresh containers per version/workload, using the same approximately
0.5-second Docker stats output stream. Idle measurements run the real Streamlit
server; welcome-banner discovery is disabled for both versions. Page trials use
Streamlit AppTest to execute the real overview and monitoring pages against the
isolated API and generated report, in their own containers. AppTest is not a
browser/WebSocket multi-session load test. Its RSS column is the process maximum;
the idle RSS column is a stage-end server observation. Page cgroup peaks include
startup/imports through completion of page execution. Median [min–max], MiB.

| Version / workload | Cgroup current | Cgroup peak | Process RSS | Sampled working-set max | Sampled CPU max % |
| --- | ---: | ---: | ---: | ---: | ---: |
| Before / idle | 64.1 [63.9–65.0] | 68.9 [68.5–69.5] | 63.9 [63.9–63.9] | 55.6 [55.2–68.7] | 94.8 [37.5–141.3] |
| Before / page | 120.0 [118.1–120.3] | 120.2 [118.1–120.5] | 171.2 [169.4–171.4] | 119.8 [117.6–120.1] | 160.8 [160.0–161.1] |
| After / idle | 63.9 [63.9–64.1] | 68.9 [68.7–69.0] | 63.9 [63.9–63.9] | 55.3 [55.1–58.7] | 125.5 [51.9–143.5] |
| After / page | 119.8 [118.1–120.2] | 120.1 [118.4–120.4] | 171.1 [169.4–171.3] | 119.5 [117.8–119.9] | 161.0 [158.0–161.8] |

These measurements do not establish a meaningful dashboard RAM reduction. CPU windows can retain startup activity just after readiness; the idle CPU
maxima are not sustained idle utilization. Cache
ownership changes cgroup peaks even when process RSS is similar. Use the ranges
and measurement mode rather than treating the lowest cgroup observation as a
safe production memory limit.


### Functional verification and remaining deployment work

All six application images passed pip checks and installed-closure validation;
runtime UID is 10001. Native and fully amd64 Compose stacks passed migrations,
health/readiness, Swagger and Streamlit HTTP availability, authentication,
customer/single/batch workflows, SHAP, report retrieval without monitoring engines
in the API, and the Streamlit monitoring page. Default startup omitted monitoring.
Normal monitoring ran over 2,509 native and 2,004 amd64 synthetic customers,
producing HTML/JSON and real local MLflow runs. Synthetic drift correctly produced
CRITICAL reports without threshold changes.

All 3,000 native-before/native-after/amd64 probabilities and predicted classes
matched exactly. Twenty synthetic SHAP explanations per architecture had maximum
additivity residuals 6.162e-7 native and 6.237e-7 amd64 (below 1e-5).
Graceful restart retained revision `0003_recommendations`; native retained
2,512 customers / 2,756 predictions / 57 explanations, and amd64 retained
2,007 / 2,007 / 2. Uvicorn completed shutdown and then re-raised SIGTERM, yielding
its expected exit 143; dashboard, database and migration exited 0. No forced
SIGKILL was needed.

The full regression suite passed: 266 tests, 85.37% branch coverage. Final Ruff,
formatting, local pip, dependency consistency, Compose validation, shell syntax
and git diff checks passed. Frozen model/development fingerprints match readiness,
and DVC reports data and pipelines up to date. Local results
are distinct from actual GitHub Actions execution; workflows were not changed
because public targets and build arguments did not change. No registry push,
cloud deployment, external scan, retraining, held-out observation access or
GenAI provider call was performed.

The Python base is pinned to the multi-platform digest of
`python:3.11.14-slim-bookworm`. Update deliberately by inspecting the intended
official tag with `docker buildx imagetools inspect`, reviewing both platform
manifests, changing the index digest and rebuilding/verifying all targets.
Base content and Python versions are fixed; Debian repository state and build
timestamps mean complete bit-for-bit rebuild reproducibility is not claimed.
The local build network required `docker buildx build --network=host`; this
changed build-time networking only, not Compose or daemon configuration.
All native targets were rebuilt consistently to retain shared base layers.
Zstd remains an optional future registry-compatible buildx export choice;
it changes transfer encoding, not runtime memory. Nothing was pushed.

Phase 14 planning can proceed. Deployment still requires approved artifact
provisioning, managed PostgreSQL/TLS connection validation, secret injection,
backups, health-check deadlines validated on native amd64, and capacity tests
with realistic concurrency and resource limits. The observed RSS/cgroup values
are lower-bound observations on a 7.65-GiB VM, not a safe minimum production RAM
recommendation. Native amd64 performance and multi-session browser memory remain
unmeasured. Keep the one-shot migration ordering and validate startup deadlines
on the intended host before rollout.

All Phase 13D verification containers and named volumes were removed. Final
application images, amd64 images and baseline comparison tags remain local;
unrelated services and resources were preserved. All six runtime images were
checked for absence of model artifacts, `.env`, builder directories, compilers
and pip-cache files. No commits or pushes were made.

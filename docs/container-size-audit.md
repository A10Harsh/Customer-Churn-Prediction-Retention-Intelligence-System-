# Phase 13C local image attribution

Baseline captured before changes on 2026-12-02: API and monitoring shared the
2.12 GB disk / 429.3 MB compressed backend image; dashboard was 1.12 GB /
215.1 MB. Linux arm64, Python 3.11.14. Package sizes below are `du -sk`
allocated bytes; classification totals use file lengths and overlap. They are
not additive to compressed image size. Raw `docker history --no-trunc` output
and package inventories are in [container-audit](container-audit/).

## Ranked candidates and decision gates

| Candidate | Baseline installed size | Owner | Safe to isolate / decision |
| --- | ---: | --- | --- |
| Bytecode | API 300.4 MiB; dashboard 128.9 MiB | All | Yes: supported pip `--no-compile`, bytecode writes disabled |
| Plotly | 187.6 MiB | Monitoring, dashboard | Yes from API; required by Evidently and dashboard charts |
| llvmlite | 168.9 MiB | API SHAP | No: SHAP/Numba dependency; not needed by monitoring |
| PyArrow | 155.1 MiB | Monitoring reference, Streamlit | Yes from API; pandas opportunistically imports it when installed |
| SciPy + libraries | 147.7 MiB | Inference, monitoring | No: estimator/calibration and statistics |
| pandas | 80.4 MiB | All | No: inference frames, reference, dashboard |
| Statsmodels | 66.2 MiB | Evidently monitoring | Yes from API; required transitive dependency |
| scikit-learn | 58.6 MiB | Frozen inference, monitoring | No from API/monitoring; absent in dashboard |
| NumPy + libraries | 70.4 MiB | All | No: numerical arrays |
| MLflow Skinny | 42.3 MiB | Monitoring tracking | Yes from API; preserve SQLite metrics/artifacts in monitoring |
| Streamlit + static assets | 39.3 MiB | Dashboard | No: frontend runtime and browser UI |
| Numba | 35.9 MiB | API SHAP | No from API; unnecessary in monitoring |
| Evidently | 34.1 MiB | Monitoring execution | Yes from API; report endpoints only read JSON |
| SQLAlchemy | 29.4 MiB | DB/API/monitoring | No: repositories, migrations and MLflow SQLite |
| pip + setuptools in venv | 27.1 MiB | Build/diagnostics | Avoid via venv without pip; keep system pip for checks, remove setuptools/wheel |
| Bundled tests | API 150.3 MiB; dashboard 58.5 MiB | Third-party packages | Retain: testing helpers are runtime imports in scientific packages |
| Package assets / shared objects | API 20.5 / 600.9 MiB | Third-party runtimes | Retain: no binary, data or metadata deletion |

## Baseline import evidence

A complete API lifespan loaded SHAP, Numba, llvmlite, pandas, scikit-learn and
PyArrow. Evidently, Plotly, Statsmodels, Matplotlib and MLflow were not imported.
Dashboard presentation/client imports loaded Streamlit, Plotly, PyArrow, pandas
and NumPy; no backend ML/monitoring modules loaded. Recommendation SDK packages
remain in the API closure for existing optional functionality. Pandera is required
because database validation imports the shared schema constants.

No GPU/CUDA/nvidia packages or duplicate distribution names were found. Final
baseline stages had no compiler, make, or Debian `-dev` packages. Python build
backends existed in the base and venv; the new venv has no pip/setuptools/wheel,
and the shared runtime uninstalls base setuptools/wheel using pip.

## Top 40 baseline directories

### API (also monitoring-capable)

| Directory | Allocated MiB | Runtime owner |
| --- | ---: | --- |
| `plotly` | 187.64 | Monitoring (Evidently), dashboard charts |
| `llvmlite` | 168.92 | API SHAP/Numba |
| `pyarrow` | 155.10 | Monitoring Parquet; dashboard Streamlit |
| `scipy` | 121.01 | API inference; monitoring statistics |
| `pandas` | 80.45 | All services |
| `statsmodels` | 66.19 | Monitoring (Evidently) |
| `sklearn` | 58.58 | API inference; monitoring |
| `mlflow` | 42.33 | Monitoring tracking |
| `numpy` | 41.40 | All services |
| `numba` | 35.90 | API SHAP |
| `evidently` | 34.10 | Monitoring execution |
| `sqlalchemy` | 29.39 | API DB/migrations; monitoring DB/MLflow |
| `numpy.libs` | 28.97 | All services |
| `scipy.libs` | 26.72 | API inference; monitoring |
| `faker` | 24.46 | Monitoring: Evidently → Litestar → Polyfactory |
| `google` | 22.23 | API recommendation SDK; monitoring authentication |
| `zstandard` | 21.15 | API recommendation: LangSmith |
| `databricks` | 16.80 | Monitoring: MLflow Skinny |
| `pip` | 16.30 | Package diagnostics/build |
| `xgboost` | 16.00 | API frozen inference; monitoring reference scores |
| `cryptography` | 14.68 | Authentication transitives |
| `nltk` | 13.86 | Monitoring: Evidently |
| `uvloop` | 13.84 | Monitoring: Evidently → Uvicorn standard |
| `psycopg_binary.libs` | 11.41 | API and monitoring PostgreSQL |
| `langsmith` | 11.25 | API recommendation SDK |
| `setuptools` | 10.81 | Build backend (removed) |
| `pygments` | 9.47 | Monitoring Rich output |
| `jupyterlab_plotly` | 8.95 | Bundled Plotly assets |
| `litestar` | 6.41 | Monitoring: Evidently |
| `pandera` | 6.27 | API/monitoring shared schema validation |
| `langchain_core` | 5.98 | API recommendation SDK |
| `narwhals` | 5.57 | scikit-learn/Plotly/Streamlit transitives |
| `pydantic_core` | 4.76 | API and monitoring validation |
| `opentelemetry` | 4.59 | Monitoring tracking/telemetry dependency |
| `pydantic` | 4.29 | API and monitoring validation |
| `shap` | 4.10 | API explanations |
| `regex` | 3.65 | Monitoring NLTK |
| `yaml` | 3.11 | Application configuration |
| `dynaconf` | 2.99 | Monitoring Evidently configuration |
| `rich` | 2.96 | Monitoring CLI |

### Dashboard

| Directory | Allocated MiB | Runtime owner |
| --- | ---: | --- |
| `plotly` | 187.64 | Monitoring (Evidently), dashboard charts |
| `pyarrow` | 155.10 | Monitoring Parquet; dashboard Streamlit |
| `pandas` | 80.45 | All services |
| `numpy` | 41.40 | All services |
| `streamlit` | 39.28 | Dashboard server and UI |
| `numpy.libs` | 28.97 | All services |
| `pydeck` | 22.98 | Dashboard Streamlit dependency |
| `pip` | 16.30 | Package diagnostics/build |
| `pillow.libs` | 13.48 | Dashboard image support |
| `setuptools` | 10.81 | Build backend (removed) |
| `altair` | 9.75 | Dashboard Streamlit charts |
| `jupyterlab_plotly` | 8.95 | Bundled Plotly assets |
| `PIL` | 8.82 | Dashboard image support |
| `narwhals` | 5.57 | Dashboard Streamlit transitive dependency |
| `tzdata` | 2.77 | Dashboard dependency/metadata |
| `pytz` | 2.75 | Dashboard dependency/metadata |
| `plotly-5.24.1.dist-info` | 2.74 | Dashboard dependency/metadata |
| `google` | 2.62 | Dashboard Streamlit transitive dependency |
| `websockets` | 1.75 | Dashboard dependency/metadata |
| `anyio` | 1.52 | Dashboard dependency/metadata |
| `jinja2` | 1.26 | Dashboard dependency/metadata |
| `charset_normalizer` | 1.16 | Dashboard dependency/metadata |
| `jsonschema` | 1.14 | Dashboard dependency/metadata |
| `urllib3` | 1.10 | Dashboard dependency/metadata |
| `packaging` | 1.07 | Dashboard dependency/metadata |
| `rpds` | 1.04 | Dashboard dependency/metadata |
| `click` | 1.02 | Dashboard dependency/metadata |
| `uvicorn` | 0.93 | Dashboard dependency/metadata |
| `dateutil` | 0.85 | Dashboard dependency/metadata |
| `starlette` | 0.83 | Dashboard dependency/metadata |
| `watchdog` | 0.77 | Dashboard dependency/metadata |
| `httpcore` | 0.75 | Dashboard dependency/metadata |
| `httpx` | 0.73 | Dashboard dependency/metadata |
| `_plotly_utils` | 0.65 | Dashboard dependency/metadata |
| `pkg_resources` | 0.57 | Dashboard dependency/metadata |
| `requests` | 0.56 | Dashboard dependency/metadata |
| `idna` | 0.54 | Dashboard dependency/metadata |
| `attr` | 0.50 | Dashboard dependency/metadata |
| `pandas-2.3.3.dist-info` | 0.40 | Dashboard dependency/metadata |
| `numpy-2.4.6.dist-info` | 0.39 | Dashboard dependency/metadata |


## Measured technique attribution

Controlled comparison images restored bytecode with Python `compileall` while
keeping the same isolated dependencies. They were used only for measurement.
Local disk values below are rounded Docker display values; compressed deltas
use exact `docker image inspect .Size` bytes converted to decimal MB.

| Technique | Comparison | Local disk saved | Compressed content saved | Decision |
| --- | --- | ---: | ---: | --- |
| API dependency isolation and runtime packaging | Combined baseline → isolated API with bytecode | ~860 MB | 156.08 MB | Keep: large reduction; full regression and import checks pass |
| API omit bytecode | Isolated compiled control → final API | ~240 MB | 54.01 MB | Keep: large size reduction; disclose slower cold boot |
| Dashboard omit duplicate venv bootstrap/build tools | Baseline → compiled control | ~30 MB | 8.83 MB | Required build-tool hygiene; not justified as a standalone optimization |
| Dashboard omit bytecode | Compiled control → final dashboard | ~223 MB | 31.88 MB | Keep: material reduction; real UI execution passes |
| Monitoring closure and omit bytecode together | Combined baseline → optional monitoring target | ~840 MB | 175.85 MB | Keep: substantial isolation, normal monitoring and MLflow pass |

Restoring API bytecode produced 1.26 GB disk / 273.23 MB compressed, versus
1.02 GB / 219.22 MB final. It reduced startup-probe RSS by only about 3.3 MiB
(under 5%), so it was rejected despite faster imports. The dashboard compiled
control was 1.09 GB / 206.29 MB, versus 867 MB / 174.41 MB final. No dependency
versions changed. Final venv layers are 625 MB (API), 519 MB (dashboard), and
849 MB (monitoring), versus 1.52 GB and 730 MB in the two baseline images.

Six identical filesystem layers are shared across all final images (about
174 MB unpacked); API and monitoring share a seventh layer containing libgomp
and runtime directories. The scientific builder/download cache is also reused,
but final venv layers are distinct and do not deduplicate every common wheel.
The API+dashboard display-size sum falls from 3.24 GB to 1.887 GB; this is not
unique physical usage because shared layers are counted in both image totals.
Monitoring adds an optional image and runs only on explicit demand.

## Assets inspected and rejected techniques

[API assets](container-audit/baseline-api-assets.json) and
[dashboard assets](container-audit/baseline-dashboard-assets.json) retain the
largest file paths and sizes. PyArrow includes a 41.7 MB Arrow library and
29.0 MB Flight library. These `.so` files are retained. Plotly includes a 4.6 MB
browser bundle and about 9 MB of Jupyter extension bundles; Streamlit includes
its own 4.7 MB Plotly component and 3.1 MB DeckGL component. No supported
package option was demonstrated to omit these assets while preserving the
installed distributions. Manual trimming was rejected: savings were small,
package data must remain intact, and browser behavior could break.

Bundled tests/testing helpers and package docs remain. Scientific packages
expose/import testing utilities, so deleting directories without a complete
supported packaging boundary would add unnecessary risk. No shared object,
package data, or distribution metadata was deleted. GPU/CPU substitutions,
Alpine/distroless bases, binary minimizers, version upgrades, lazy SHAP startup,
and extra services were not introduced. Existing CPU XGBoost 3.2.0 remains
hash-pinned; 3,000 synthetic probabilities match bit-for-bit.

Final top-40 inventories and category sizes are in `container-audit/final-*-packages.json`;
raw full layer histories are in `container-audit/final-*-history.jsonl`. All
final venv inventories have zero bytecode, no duplicate distributions, no GPU
packages and no pip/setuptools/wheel. System pip remains solely available for
`pip --python /opt/venv check`; system setuptools/wheel are uninstalled. BuildKit
pip caches stay outside final layers. The acceptance evidence and resource
limits are documented in [deployment.md](deployment.md#phase-13c-results-and-decision-gates).

## Phase 13D results

The native host is Apple Silicon; Docker reports `aarch64`, 8 CPUs and
8,217,341,952 bytes of VM RAM. The three Phase 13C images are retained locally
under `phase13d-before` tags. The pre-13C image is no longer available, so its
single historical 19.06-second observation cannot be reproduced as a ten-run
comparison. No emulated amd64 timings will be treated as deployment performance.

The API baseline contains zero site-packages `.pyc` files, has
`PYTHONDONTWRITEBYTECODE=1`, and UID 10001 cannot write site-packages. Missing
bytecode and recurring compilation are confirmed. The import-time trace is in
`container-audit/phase13d-importtime-before.txt`; self time includes module
execution and import overhead, not only compilation. SHAP is initialized in
`create_app`'s lifespan, before readiness, so a move to deferred first-request
SHAP initialization is rejected. No SHAP or inference-lock behavior is changed.

A separate startup delay was observed in Streamlit's welcome-banner external-IP
lookup. The installed `streamlit.web.bootstrap._print_url` calls
`net_util.get_external_ip` in headless mode unless the welcome message is hidden
or a browser address is configured. Dashboard health requests timed out during
this call. This environment's network discovery delay must be distinguished
from the historical bytecode-related regression.

The dashboard already has an isolated locked dependency manifest. Its source
imports only standard-library modules, its own `app` modules, Streamlit,
python-dotenv, HTTPX, pandas and Plotly. There are no `retention` imports to pull
in backend modules. The installed/imported inventory is recorded in
`container-audit/phase13d-dashboard-imports.json`. Unloaded packages are not
necessarily removable: declared runtime dependencies must remain installed.
No arbitrary package files or assets were deleted to meet a size target.

### Repeated native startup results

“Cold” means fresh Compose containers and a newly initialized PostgreSQL volume,
with images already present. Host/VM page caches were not dropped. “Stack ready”
is return of `docker compose up -d --wait`; first HTTP readiness is polled
separately at approximately 100 ms, against `/health/ready` and
`/_stcore/health`. The Compose health checks retain their existing five-second
interval. Tests are native Linux arm64; no builds ran during the repeated
measurements. The first baseline run overlapped the initial import diagnostic;
its 53.35-second result is retained and does not determine the median.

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

Component probes are separate container processes, not additive spans of the
Compose runs. API imports already import the SHAP module; explanation service
construction measures the remaining initialization. Migration ordering is
unchanged and is not the cause of the network-dependent dashboard wait.
Filesystem/cache effects are uncontrolled and cannot be ruled out as contributors
to variation; they are not asserted as the cause of the historical regression.

The retained change precompiles SciPy's runtime Python modules (excluding
bundled test modules) and application source with supported `compileall`, in
builder stages. Source files and all package assets remain present. Other
site-packages remain uncompiled. API import median improves 21.9%; total stack
median improves 63.3%, primarily by disabling Streamlit's welcome-banner network
lookup using `--logger.hideWelcomeMessage true`. Its existing non-root user,
model checks, eager SHAP lifecycle and inference lock remain unchanged. The API
image grows from 1.02 to 1.04 GB (display-rounded), and compressed content from
219.2 to 224.4 MB (2.35%). Restoring all bytecode remains rejected: the Phase 13C
control grew to 1.26 GB / 273.2 MB, exceeding this phase's 5% growth gate.

The dashboard stays at 867 MB / 174.4 MB. No safe additional dependency removal
met the 5% slimming gate; its manifest and functionality are retained. All 3,000
native synthetic prediction probabilities matched bit-for-bit using hexadecimal
float representations, with identical predicted classes.

### Architecture and dependency findings

All installed versions and distribution names match across architectures:
77 distributions for API, 41 for dashboard, and 109 for monitoring. All six
images pass `pip check`; neither architecture includes CUDA, NCCL or `nvidia-*`
distributions. Both use the existing hash-pinned `xgboost-cpu==3.2.0` wheels.
Under emulated amd64, all 3,000 synthetic probabilities and classes match native
execution exactly; the maximum absolute probability difference is zero. No
emulated latency, startup or RAM result is used as deployment evidence.

| Image | arm64 Phase 13C disk / compressed layers | arm64 Phase 13D disk / compressed layers | amd64 Phase 13D disk / compressed layers |
| --- | ---: | ---: | ---: |
| API | 1.02 GB / 219.20 MB | 1.04 GB / 224.35 MB | 1.01 GB / 229.75 MB |
| Dashboard | 867 MB / 174.40 MB | 867 MB / 174.40 MB | 859 MB / 179.19 MB |
| Monitoring | 1.28 GB / 253.44 MB | 1.28 GB / 253.44 MB | 1.25 GB / 260.05 MB |

Disk figures are Docker Desktop's display-rounded local image accounting.
Compressed figures above sum OCI layer descriptors from local image exports,
excluding configuration, manifests and attestations; therefore they are slightly
smaller than the earlier `docker image inspect .Size` content totals. Raw
per-layer histories, exact compressed descriptors and top-40 directory inventories
are recorded separately for each architecture in `container-audit`.

The smaller amd64 disk figures do not imply a smaller download: the amd64
Debian/Python base layers expand to about 148 MB versus 174 MB on arm64, while
amd64 wheels have different native-library sizes and compression ratios. Examples
of amd64 minus arm64 allocated package size: PyArrow +14.44 MiB, scikit-learn
−8.32 MiB, SciPy −8.29 MiB, NumPy +3.30 MiB, llvmlite +3.21 MiB,
SciPy libraries +2.74 MiB, CPU XGBoost +2.44 MiB, psycopg binary libraries
−2.22 MiB, pandas −1.98 MiB, NumPy libraries −1.79 MiB and Pillow −1.62 MiB.
These are different architecture wheels at identical versions, not added or
removed functionality. Pure-Python files are retained on both architectures;
small metadata/cache differences must not be interpreted as removed packages.

Six identical base layers are shared by all three targets within each
architecture. Their compressed content is 47.34 MB on arm64 and 47.69 MB on
amd64. API and monitoring also share the libgomp/runtime-directory layer.
The native API + dashboard + PostgreSQL union contains 510.70 MB of compressed
layers, counted once by digest. Docker's per-image `SharedSize`/`UniqueSize`
reflect all locally retained baseline images, so those numbers are recorded as
local observations rather than treated as a deployment-only footprint.

Every directory in either architecture's top-40 inventory has a file-content
attribution in `container-audit/phase13d-architecture-attribution.json`.
SHA256 inventories distinguish identical files with different directory-block
allocation from changed native libraries and wheel metadata. SHAP's top-level
`_kernel_lib` has the expected architecture-specific ABI filename; it belongs to
the same pinned SHAP distribution on both platforms. `typing_extensions.py` is
identical. No unexplained dependency additions remain.

The final five-repetition API and dashboard memory/CPU tables, prediction latency
ranges, sampling caveats and functional results are in the
[deployment results](deployment.md#phase-13d-results). Memory reduction was not
established; the retained benefit is startup reliability within the size gate.

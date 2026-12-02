#!/usr/bin/env bash
# Run the local FastAPI and Streamlit pair in the foreground.
set -euo pipefail

root_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
cd -- "$root_dir"
umask 077
runtime_dir="$root_dir/.runtime"
python_bin="$root_dir/.venv/bin/python"
streamlit_bin="$root_dir/.venv/bin/streamlit"

if [[ ! -x "$python_bin" || ! -x "$streamlit_bin" ]]; then
  echo "Missing project .venv or Streamlit. Install the existing project dependencies first." >&2
  exit 1
fi
source "$root_dir/.venv/bin/activate"
if [[ ! -f "$root_dir/.env" ]]; then
  echo "Missing .env configuration. See .env.example." >&2
  exit 1
fi
# Use python-dotenv's exec-based runner. Never source .env as shell commands.
dotenv=("$python_bin" -m dotenv -f "$root_dir/.env" run --no-override)

# No credentials are printed. This read-only check validates configuration,
# required imports, frozen artifacts, PostgreSQL, and both bind addresses.
if ! settings="$("${dotenv[@]}" "$python_bin" -c '
import hashlib
import importlib
import json
import os
import socket
from pathlib import Path
from retention.api.config import APISettings
from retention.database.connection import create_database_engine

for name in ("uvicorn", "streamlit", "fastapi", "sqlalchemy", "psycopg", "shap"):
    importlib.import_module(name)
settings = APISettings.load()
web_port = int(os.getenv("STREAMLIT_PORT", "8501"))
timeout = int(os.getenv("APP_STARTUP_TIMEOUT", "90"))
if not 1 <= web_port <= 65535 or not 1 <= timeout <= 300:
    raise ValueError("STREAMLIT_PORT or APP_STARTUP_TIMEOUT is outside allowed bounds")
if web_port == settings.port:
    raise ValueError("API_PORT and STREAMLIT_PORT must differ")
manifest = json.loads(Path("artifacts/final_model/readiness.json").read_text())
artifact = Path("artifacts/final_model/predictor.joblib")
if hashlib.sha256(artifact.read_bytes()).hexdigest() != manifest["model_sha256"]:
    raise ValueError("Frozen model fingerprint mismatch")
engine = create_database_engine()
engine.dispose()
for host, port in ((settings.host, settings.port), ("127.0.0.1", web_port)):
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            probe.bind((host, port))
        except OSError as exc:
            raise RuntimeError(f"Port {port} is unavailable on {host}") from exc
ready_host = "127.0.0.1" if settings.host in ("0.0.0.0", "localhost") else settings.host
print(settings.host, settings.port, web_port, ready_host, timeout, settings.request_timeout_seconds)
' 2>"$runtime_dir.preflight.log")"; then
  cat "$runtime_dir.preflight.log" >&2
  rm -f -- "$runtime_dir.preflight.log"
  exit 1
fi
rm -f -- "$runtime_dir.preflight.log"
read -r api_host api_port web_port ready_host startup_timeout keepalive_timeout <<< "$settings"

mkdir -p -- "$runtime_dir"
if ! mkdir -- "$runtime_dir/active.lock" 2>/dev/null; then
  # A stale lock may be removed only when no recorded process still matches.
  if [[ -f "$runtime_dir/owner.pid" ]]; then
    IFS='|' read -r owner_pid owner_start < "$runtime_dir/owner.pid" || true
    if [[ "${owner_pid:-}" =~ ^[1-9][0-9]*$ ]] && [[ "$(ps -p "$owner_pid" -o lstart= 2>/dev/null | xargs)" == "${owner_start:-}" ]]; then
      echo "Application startup is already active (PID $owner_pid)." >&2
      exit 1
    fi
  fi
  if [[ -f "$runtime_dir/api.pid" || -f "$runtime_dir/streamlit.pid" ]]; then
    echo "PID records exist. Run bash scripts/stop_app.sh before starting again." >&2
    exit 1
  fi
  rmdir -- "$runtime_dir/active.lock" 2>/dev/null || true
  if ! mkdir -- "$runtime_dir/active.lock" 2>/dev/null; then
    echo "Another application startup is in progress." >&2
    exit 1
  fi
fi

owner_start="$(ps -p "$$" -o lstart= | xargs)"
printf '%s|%s\n' "$$" "$owner_start" > "$runtime_dir/owner.pid"
api_pid=""
web_pid=""
cleanup() {
  trap - EXIT INT TERM
  if [[ -f "$runtime_dir/owner.pid" ]] && [[ "$(cat "$runtime_dir/owner.pid")" == "$$|$owner_start" ]]; then
    bash "$root_dir/scripts/stop_app.sh" >/dev/null
  fi
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

process_start() { ps -p "$1" -o lstart= 2>/dev/null | xargs; }
process_running() {
  local state
  state="$(ps -p "$1" -o stat= 2>/dev/null || true)"
  [[ -n "$state" && "$state" != *Z* ]]
}
record_pid() {
  local role="$1" pid="$2" started
  started="$(process_start "$pid")"
  [[ -n "$started" ]] || return 1
  printf '%s|%s\n' "$pid" "$started" > "$runtime_dir/$role.pid"
}

export API_HOST="$api_host" API_PORT="$api_port"
"${dotenv[@]}" "$python_bin" -m uvicorn retention.api.app:create_app --factory \
  --host "$api_host" --port "$api_port" --timeout-keep-alive "$keepalive_timeout" \
  > "$runtime_dir/api.log" 2>&1 &
api_pid=$!
record_pid api "$api_pid"

api_url="http://$ready_host:$api_port"
ready=0
for ((second=0; second<startup_timeout; second++)); do
  if ! process_running "$api_pid"; then
    echo "FastAPI exited during startup. See $runtime_dir/api.log" >&2
    exit 1
  fi
  if "$python_bin" -c 'import json,sys,urllib.request; data=json.load(urllib.request.urlopen(sys.argv[1], timeout=1)); sys.exit(0 if data.get("status") == "ready" else 1)' "$api_url/health/ready" >/dev/null 2>&1; then
    ready=1
    break
  fi
  sleep 1
done
if [[ "$ready" -ne 1 ]]; then
  echo "FastAPI readiness timed out. See $runtime_dir/api.log" >&2
  exit 1
fi

export DASHBOARD_API_URL="$api_url"
# The wrapper reads the existing .env and passes the local API key only through
# process environment. Its shell is replaced by Streamlit immediately.
"${dotenv[@]}" bash -c 'export DASHBOARD_API_KEY="${DASHBOARD_API_KEY:-${API_KEY:-}}"; exec "$1" run "$2" --server.address 127.0.0.1 --server.port "$3" --server.headless true' \
  bash "$streamlit_bin" "$root_dir/app/streamlit_app.py" "$web_port" \
  > "$runtime_dir/streamlit.log" 2>&1 &
web_pid=$!
record_pid streamlit "$web_pid"
web_url="http://127.0.0.1:$web_port"
ready=0
for ((second=0; second<startup_timeout; second++)); do
  if ! process_running "$web_pid"; then
    echo "Streamlit exited during startup. See $runtime_dir/streamlit.log" >&2
    exit 1
  fi
  if "$python_bin" -c 'import sys,urllib.request; urllib.request.urlopen(sys.argv[1], timeout=1)' "$web_url/_stcore/health" >/dev/null 2>&1; then
    ready=1
    break
  fi
  sleep 1
done
if [[ "$ready" -ne 1 ]]; then
  echo "Streamlit startup timed out. See $runtime_dir/streamlit.log" >&2
  exit 1
fi

echo "FastAPI ready: $api_url (PID $api_pid)"
echo "Streamlit ready: $web_url (PID $web_pid)"
echo "Logs: $runtime_dir/api.log and $runtime_dir/streamlit.log"
echo "Press Ctrl+C to stop both services, or run bash scripts/stop_app.sh."
while process_running "$api_pid" && process_running "$web_pid"; do
  sleep 1
done
echo "A service exited; stopping the application pair." >&2
wait "$api_pid" "$web_pid" 2>/dev/null || true

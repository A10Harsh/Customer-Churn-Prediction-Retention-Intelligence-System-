#!/usr/bin/env bash
# Stop only services whose PID, start time, and command match this project.
set -euo pipefail

root_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
runtime_dir="$root_dir/.runtime"

process_start() {
  ps -p "$1" -o lstart= 2>/dev/null | xargs
}

matches() {
  local role="$1" pid="$2" started="$3" current command
  [[ "$pid" =~ ^[1-9][0-9]*$ ]] || return 1
  current="$(process_start "$pid")"
  [[ "$(ps -p "$pid" -o stat= 2>/dev/null || true)" != *Z* ]] || return 1
  [[ -n "$current" && "$current" == "$started" ]] || return 1
  command="$(ps -p "$pid" -o command= 2>/dev/null || true)"
  case "$role" in
    api) [[ "$command" == *"-m uvicorn retention.api.app:create_app --factory"* ]] ;;
    streamlit) [[ "$command" == *"$root_dir/app/streamlit_app.py"* && "$command" == *"streamlit"* ]] ;;
    *) return 1 ;;
  esac
}

stop_role() {
  local role="$1" file pid started tick
  file="$runtime_dir/$role.pid"
  [[ -f "$file" ]] || return 0
  IFS='|' read -r pid started < "$file" || true
  if [[ -z "${pid:-}" || -z "${started:-}" ]] || ! matches "$role" "$pid" "$started"; then
    echo "Removing stale $role PID record."
    rm -f -- "$file"
    return 0
  fi
  echo "Stopping $role (PID $pid)..."
  kill -TERM "$pid" 2>/dev/null || true
  for ((tick=0; tick<50; tick++)); do
    if ! matches "$role" "$pid" "$started"; then
      rm -f -- "$file"
      return 0
    fi
    sleep 0.2
  done
  if matches "$role" "$pid" "$started"; then
    echo "$role did not stop gracefully; forcing PID $pid."
    kill -KILL "$pid" 2>/dev/null || true
  fi
  rm -f -- "$file"
}

if [[ ! -d "$runtime_dir" ]]; then
  echo "Application is already stopped."
  exit 0
fi
stop_role streamlit
stop_role api
rm -f -- "$runtime_dir/owner.pid"
rmdir -- "$runtime_dir/active.lock" 2>/dev/null || true
echo "Application services stopped."

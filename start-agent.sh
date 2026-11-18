#!/usr/bin/env bash
# Workstation: connect directly to Orin; both URLs may be overridden in the environment.
set -eu
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
export COFFEE_CAMERA_URL="${COFFEE_CAMERA_URL:-http://192.168.0.11:8003}"
export COFFEE_VLA_URL="${COFFEE_VLA_URL:-http://127.0.0.1:8001}"
python=python3
if [[ -x .venv/bin/python ]]; then python=.venv/bin/python; fi
case "${1:-}" in
  '') mode=--teleop ;;
  --check) mode=--check ;;
  *) echo 'Usage: bash start-agent.sh [--check]' >&2; exit 2 ;;
esac
exec "$python" -m starbucks_agent.app --config config/default.yaml --port "${COFFEE_AGENT_PORT:-8765}" "$mode"

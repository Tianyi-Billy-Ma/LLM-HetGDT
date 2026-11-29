#!/usr/bin/env bash
# Terminal entry point. Python logic lives in src/llm_hetgdt/.
# Usage: scripts/run.sh [configs/<name>.yaml]
set -euo pipefail
cd "$(dirname "$0")/.."
uv run python -m llm_hetgdt.main "${1:-configs/synthetic.yaml}"

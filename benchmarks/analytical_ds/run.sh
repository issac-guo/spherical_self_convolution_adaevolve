#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

SEARCH="${SKYDISCOVER_ALGO:-${SKYDISCOVER_SEARCH:-adaevolve}}"
ITERATIONS="${SKYDISCOVER_ITERATIONS:-100}"
MODEL="${SKYDISCOVER_MODEL:-}"
API_BASE="${SKYDISCOVER_API_BASE:-}"
ENABLE_AGENTIC="${SKYDISCOVER_AGENTIC:-0}"
TIMESTAMP="$(date +"%Y%m%d_%H%M%S")"
OUTPUT_DIR="${SKYDISCOVER_OUTPUT_DIR:-${SCRIPT_DIR}/outputs/${SEARCH}_${ITERATIONS}_${TIMESTAMP}}"

mkdir -p "${OUTPUT_DIR}"
cd "${REPO_ROOT}"

if [[ -z "${VECTORENGINE_API_KEY:-}" && -f "${REPO_ROOT}/test_model.py" ]]; then
  VECTORENGINE_API_KEY="$(
    python - <<'PY'
import ast
from pathlib import Path

text = Path("test_model.py").read_text(encoding="utf-8")
tree = ast.parse(text)
for node in ast.walk(tree):
    if isinstance(node, ast.keyword) and node.arg == "api_key":
        value = ast.literal_eval(node.value)
        if value:
            print(value)
        break
PY
  )"
  export VECTORENGINE_API_KEY
fi

export http_proxy=""
export https_proxy=""
export HTTP_PROXY=""
export HTTPS_PROXY=""
export ALL_PROXY=""
export all_proxy=""
export no_proxy=""

if command -v uv >/dev/null 2>&1; then
  RUNNER=(uv run --extra math skydiscover-run)
elif command -v skydiscover-run >/dev/null 2>&1; then
  RUNNER=(skydiscover-run)
else
  RUNNER=(python -c "from skydiscover.cli import main; raise SystemExit(main())")
fi

CMD=(
  "${RUNNER[@]}"
  "${SCRIPT_DIR}/initial_program.py"
  "${SCRIPT_DIR}/evaluator.py"
  --config
  "${SCRIPT_DIR}/config.yaml"
  --search
  "${SEARCH}"
  --iterations
  "${ITERATIONS}"
  --output
  "${OUTPUT_DIR}"
)

if [[ -n "${MODEL}" ]]; then
  CMD+=(--model "${MODEL}")
fi

if [[ -n "${API_BASE}" ]]; then
  CMD+=(--api-base "${API_BASE}")
fi

if [[ "${ENABLE_AGENTIC}" == "1" ]]; then
  CMD+=(--agentic)
fi

echo "Running spherical_self_convolution_analytical benchmark"
echo "  repo root : ${REPO_ROOT}"
echo "  benchmark : ${SCRIPT_DIR}"
echo "  search    : ${SEARCH}"
echo "  iterations: ${ITERATIONS}"
echo "  output    : ${OUTPUT_DIR}"
if [[ -n "${MODEL}" ]]; then
  echo "  model     : ${MODEL}"
fi
if [[ "${ENABLE_AGENTIC}" == "1" ]]; then
  echo "  agentic   : enabled"
fi
echo

"${CMD[@]}"

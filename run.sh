#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="${SCRIPT_DIR}"
BENCHMARK_DIR="${SKYDISCOVER_BENCHMARK_DIR:-${REPO_ROOT}/benchmarks/analytical_ds}"
ITERATIONS="${SKYDISCOVER_ITERATIONS:-200}"
ALGORITHM="${SKYDISCOVER_ALGO:-adaevolve}"
MODEL="${SKYDISCOVER_MODEL:-}"
API_BASE="${SKYDISCOVER_API_BASE:-}"
ENABLE_AGENTIC="${SKYDISCOVER_AGENTIC:-0}"
TIMESTAMP="$(date +"%Y%m%d_%H%M%S")"
OUTPUT_DIR="${SKYDISCOVER_OUTPUT_DIR:-${REPO_ROOT}/outputs/spherical_self_convolution_${ALGORITHM}_${TIMESTAMP}}"

mkdir -p "${OUTPUT_DIR}"
cd "${REPO_ROOT}"

export http_proxy=""
export https_proxy=""
export HTTP_PROXY=""
export HTTPS_PROXY=""
export ALL_PROXY=""
export all_proxy=""
export no_proxy=""

if [[ ! -d "${BENCHMARK_DIR}" ]]; then
  echo "Error: benchmark directory '${BENCHMARK_DIR}' not found" >&2
  exit 1
fi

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

if [[ -x "${REPO_ROOT}/.venv/bin/python" ]]; then
  RUNNER=("${REPO_ROOT}/.venv/bin/python")
elif command -v uv >/dev/null 2>&1; then
  RUNNER=(uv run --extra math python)
elif command -v python >/dev/null 2>&1; then
  RUNNER=(python)
else
  echo "Error: no Python runtime found (.venv/bin/python, uv, or python)" >&2
  exit 1
fi

CMD=(
  "${RUNNER[@]}"
  -c
  "import sys; sys.path.insert(0, '${REPO_ROOT}'); from skydiscover.cli import main; raise SystemExit(main())"
  "${BENCHMARK_DIR}/initial_program.py"
  "${BENCHMARK_DIR}/evaluator.py"
  --config
  "${BENCHMARK_DIR}/config.yaml"
  --search
  "${ALGORITHM}"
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

echo "Running spherical_self_convolution benchmark"
echo "  repo root : ${REPO_ROOT}"
echo "  benchmark : ${BENCHMARK_DIR}"
echo "  python    : ${RUNNER[0]}"
echo "  algorithm : ${ALGORITHM}"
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

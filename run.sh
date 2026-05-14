#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="${SCRIPT_DIR}"
BENCHMARK_DIR="${REPO_ROOT}/benchmarks/analytical_ds"

ITERATIONS="${SKYDISCOVER_ITERATIONS:-100}"
ALGORITHM="${SKYDISCOVER_ALGO:-adaevolve}"
MODEL="${SKYDISCOVER_MODEL:-deepseek-v4-pro}"
API_BASE="${SKYDISCOVER_API_BASE:-https://api.vectorengine.ai/v1}"
ENABLE_AGENTIC="${SKYDISCOVER_AGENTIC:-0}"
TIMESTAMP="$(date +"%Y%m%d_%H%M%S")"
OUTPUT_DIR="${SKYDISCOVER_OUTPUT_DIR:-${REPO_ROOT}/outputs/analytical_ds_${ALGORITHM}_${TIMESTAMP}}"

mkdir -p "${OUTPUT_DIR}"
cd "${REPO_ROOT}"

export http_proxy=""
export https_proxy=""
export HTTP_PROXY=""
export HTTPS_PROXY=""
export ALL_PROXY=""
export all_proxy=""
export no_proxy=""

if [[ -z "${VECTORENGINE_API_KEY:-}" && -f "${REPO_ROOT}/test_model.py" ]]; then
  VECTORENGINE_API_KEY="$(sed -n 's/.*api_key *= *"\([^"]*\)".*/\1/p' "${REPO_ROOT}/test_model.py" | head -n 1)"
  export VECTORENGINE_API_KEY
fi

if [[ -z "${VECTORENGINE_API_KEY:-}" ]]; then
  echo "Error: VECTORENGINE_API_KEY is not set and no hardcoded key was found" >&2
  echo "Run: export VECTORENGINE_API_KEY='your-api-key'" >&2
  exit 1
fi

if ! command -v uv >/dev/null 2>&1; then
  echo "Error: uv not found in PATH" >&2
  exit 1
fi

CMD=(
  uv run skydiscover-run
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

echo "Running analytical_ds benchmark"
echo "  repo root : ${REPO_ROOT}"
echo "  benchmark : ${BENCHMARK_DIR}"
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

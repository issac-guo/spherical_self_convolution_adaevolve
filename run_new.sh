#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="${SCRIPT_DIR}"
BENCHMARK_DIR="${SKYDISCOVER_BENCHMARK_DIR:-/Volumes/T8/Guo/spherical_self_convolution_adaevolve/benchmarks/analytical_ds}"

REQUESTED_ENV="${SKYDISCOVER_CONDA_ENV:-deepevolve_local}"
FALLBACK_ENV="${SKYDISCOVER_FALLBACK_ENV:-openevolve_local}"
ITERATIONS="${SKYDISCOVER_ITERATIONS:-100}"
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

if ! command -v conda >/dev/null 2>&1; then
  echo "Error: conda not found in PATH" >&2
  exit 1
fi

choose_env() {
  local wanted="$1"
  local fallback="$2"

  if conda env list | awk '{print $1}' | grep -qx "${wanted}"; then
    printf '%s\n' "${wanted}"
    return 0
  fi

  if conda env list | awk '{print $1}' | grep -qx "${fallback}"; then
    printf '%s\n' "${fallback}"
    return 0
  fi

  return 1
}

CONDA_ENV="$(choose_env "${REQUESTED_ENV}" "${FALLBACK_ENV}")" || {
  echo "Error: neither '${REQUESTED_ENV}' nor fallback '${FALLBACK_ENV}' exists" >&2
  exit 1
}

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

CMD=(
  conda run --no-capture-output -n "${CONDA_ENV}"
  python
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

echo "Running spherical_self_convolution_analytical benchmark"
echo "  repo root : ${REPO_ROOT}"
echo "  benchmark : ${BENCHMARK_DIR}"
echo "  conda env : ${CONDA_ENV}"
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

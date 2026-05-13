#!/usr/bin/env bash
set -u

CLAUDE_BIN="${CLAUDE_BIN:-claude}"
PROMPT="${PROMPT:-Reply with exactly OK.}"
MAX_CONCURRENCY="${MAX_CONCURRENCY:-10}"
ROUNDS="${ROUNDS:-2}"
TIMEOUT_SECONDS="${TIMEOUT_SECONDS:-60}"
COOLDOWN_SECONDS="${COOLDOWN_SECONDS:-3}"
MODEL="${MODEL:-}"
EFFORT="${EFFORT:-low}"

run_one() {
  local concurrency="$1"
  local round="$2"
  local index="$3"
  local start end pid exit_code

  start="$(date +%s)"

  local cmd=(
    "$CLAUDE_BIN"
    -p
    --output-format json
    --no-session-persistence
    --tools ""
    --effort "$EFFORT"
  )

  if [[ -n "$MODEL" ]]; then
    cmd+=(--model "$MODEL")
  fi

  cmd+=("$PROMPT")

  "${cmd[@]}" >/tmp/claude_conc_${concurrency}_${round}_${index}.out \
    2>/tmp/claude_conc_${concurrency}_${round}_${index}.err &

  pid=$!

  while kill -0 "$pid" >/dev/null 2>&1; do
    end="$(date +%s)"
    if (( end - start >= TIMEOUT_SECONDS )); then
      kill "$pid" >/dev/null 2>&1 || true
      sleep 1
      kill -9 "$pid" >/dev/null 2>&1 || true
      wait "$pid" >/dev/null 2>&1 || true
      echo "timeout"
      return 124
    fi
    sleep 1
  done

  wait "$pid"
  exit_code=$?

  if [[ "$exit_code" -eq 0 ]]; then
    echo "ok"
  else
    echo "error"
  fi

  return "$exit_code"
}

last_ok=0

for (( concurrency=1; concurrency<=MAX_CONCURRENCY; concurrency++ )); do
  echo "== Testing concurrency: $concurrency =="

  total=0
  ok=0
  error=0
  timeout=0

  for (( round=1; round<=ROUNDS; round++ )); do
    pids=()
    files=()

    for (( i=1; i<=concurrency; i++ )); do
      f="/tmp/claude_conc_result_${concurrency}_${round}_${i}"
      run_one "$concurrency" "$round" "$i" > "$f" &
      pids+=("$!")
      files+=("$f")
    done

    for pid in "${pids[@]}"; do
      wait "$pid" || true
    done

    for f in "${files[@]}"; do
      result="$(cat "$f")"
      total=$((total + 1))

      case "$result" in
        ok) ok=$((ok + 1)) ;;
        timeout) timeout=$((timeout + 1)) ;;
        *) error=$((error + 1)) ;;
      esac
    done
  done

  echo "total=$total ok=$ok error=$error timeout=$timeout"

  if [[ "$error" -eq 0 && "$timeout" -eq 0 ]]; then
    last_ok="$concurrency"
  else
    echo "Stopped at concurrency=$concurrency because failures/timeouts appeared."
    break
  fi

  sleep "$COOLDOWN_SECONDS"
done

echo
echo "Last fully successful concurrency: $last_ok"

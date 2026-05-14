#!/usr/bin/env python3
"""Probe a single DeepSeek V4 call against the real first-generation prompt.

This script is designed to validate whether the OpenAI-compatible endpoint
returns only `reasoning_content` while leaving `message.content` empty for the
analytical_ds benchmark's first generation prompt.
"""

from __future__ import annotations

import argparse
import ast
import asyncio
import json
import os
import sys
import tempfile
import time
from pathlib import Path

from openai import OpenAI


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from skydiscover.runner import Runner
from skydiscover.search.default_discovery_controller import DiscoveryControllerInput
from skydiscover.search.route import get_discovery_controller

DEFAULT_BENCHMARK_DIR = REPO_ROOT / "benchmarks" / "analytical_ds"
DEFAULT_CONFIG = DEFAULT_BENCHMARK_DIR / "config.yaml"
DEFAULT_INITIAL = DEFAULT_BENCHMARK_DIR / "initial_program.py"
DEFAULT_EVALUATOR = DEFAULT_BENCHMARK_DIR / "evaluator.py"
DEFAULT_BASE_URL = "https://api.vectorengine.ai/v1"
DEFAULT_MODEL = "deepseek-v4-pro"


def _extract_api_key_from_test_model() -> str | None:
    test_model_path = REPO_ROOT / "test_model.py"
    if not test_model_path.exists():
        return None

    tree = ast.parse(test_model_path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.keyword) and node.arg == "api_key":
            value = ast.literal_eval(node.value)
            if value:
                return value
    return None


def resolve_api_key() -> str:
    api_key = os.environ.get("VECTORENGINE_API_KEY") or _extract_api_key_from_test_model()
    if not api_key:
        raise RuntimeError(
            "No API key found. Set VECTORENGINE_API_KEY or keep test_model.py with api_key=..."
        )
    return api_key


async def build_first_generation_prompt(
    initial_program: Path,
    evaluator: Path,
    config_path: Path,
) -> dict[str, str]:
    output_dir = Path(tempfile.mkdtemp(prefix="deepseek_v4_probe_"))
    runner = Runner(
        initial_program_path=str(initial_program),
        evaluation_file=str(evaluator),
        config_path=str(config_path),
        output_dir=str(output_dir),
    )

    controller_input = DiscoveryControllerInput(
        config=runner.config,
        evaluation_file=runner.evaluation_file,
        database=runner.database,
        file_suffix=runner.config.file_suffix,
        output_dir=runner.output_dir,
    )
    runner.discovery_controller = get_discovery_controller(controller_input)

    await runner._add_initial_program(0)
    controller = runner.discovery_controller
    controller._ensure_all_islands_seeded()

    parent_dict, context_programs_dict = controller.database.sample(
        controller.num_context_programs,
        force_exploration=False,
    )
    parent = list(parent_dict.values())[0]

    siblings = []
    if hasattr(controller.database, "get_children"):
        try:
            siblings = controller.database.get_children(parent.id)
        except Exception:
            siblings = []

    prompt = controller.context_builder.build_prompt(
        parent_dict,
        {
            "program_metrics": parent.metrics,
            "other_context_programs": context_programs_dict,
            "paradigm": None,
            "siblings": siblings,
            "error_context": None,
        },
    )
    return prompt


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Send one DeepSeek V4 request using the analytical_ds first-generation prompt."
    )
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL)
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--timeout", type=int, default=180)
    parser.add_argument("--initial-program", default=str(DEFAULT_INITIAL))
    parser.add_argument("--evaluator", default=str(DEFAULT_EVALUATOR))
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument(
        "--simple",
        action="store_true",
        help="Use a minimal prompt instead of the real analytical_ds first-generation prompt.",
    )
    parser.add_argument(
        "--dump-json",
        action="store_true",
        help="Print the raw response JSON (truncated only by your terminal).",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    for key in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "all_proxy"):
        os.environ[key] = ""

    if args.simple:
        prompt = {
            "system": "Return exactly one SEARCH/REPLACE diff block and nothing else.",
            "user": (
                "Current code:\n```python\nx = 1\n```\n"
                "Change it to x = 2 and return only the SEARCH/REPLACE diff block."
            ),
        }
    else:
        prompt = asyncio.run(
            build_first_generation_prompt(
                initial_program=Path(args.initial_program),
                evaluator=Path(args.evaluator),
                config_path=Path(args.config),
            )
        )

    client = OpenAI(
        api_key=resolve_api_key(),
        base_url=args.base_url,
        timeout=args.timeout,
        max_retries=0,
    )

    extra_body = None
    try:
        from skydiscover.config import load_config

        cfg = load_config(args.config)
        if cfg.llm.models:
            extra_body = getattr(cfg.llm.models[0], "extra_body", None)
    except Exception:
        extra_body = None

    start = time.time()
    request_kwargs = dict(
        model=args.model,
        messages=[
            {"role": "system", "content": prompt["system"]},
            {"role": "user", "content": prompt["user"]},
        ],
        max_tokens=args.max_tokens,
        temperature=args.temperature,
    )
    if extra_body:
        request_kwargs["extra_body"] = extra_body
    response = client.chat.completions.create(**request_kwargs)
    elapsed = time.time() - start

    choice = response.choices[0]
    message = choice.message
    content = message.content or ""
    reasoning = getattr(message, "reasoning_content", None) or ""

    print(f"model={response.model}")
    print(f"elapsed_seconds={elapsed:.2f}")
    print(f"finish_reason={choice.finish_reason!r}")
    print(f"system_chars={len(prompt['system'])}")
    print(f"user_chars={len(prompt['user'])}")
    print(f"content_chars={len(content)}")
    print(f"reasoning_chars={len(reasoning)}")
    print(f"usage={json.dumps(response.usage.model_dump(), ensure_ascii=False)}")
    print()
    print("content_preview:")
    print(content[:1000] or "<empty>")
    print()
    print("reasoning_preview:")
    print(reasoning[:1000] or "<empty>")

    if args.dump_json:
        print()
        print("raw_response_json:")
        print(json.dumps(response.model_dump(), ensure_ascii=False, indent=2))

    if not content and reasoning:
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

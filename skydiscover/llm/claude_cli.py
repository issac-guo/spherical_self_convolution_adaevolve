"""Claude CLI-backed LLM transport."""

import asyncio
import itertools
import logging
import os
import subprocess
import time
from typing import Any, Dict, List, Optional

from skydiscover.config import LLMModelConfig
from skydiscover.llm.base import LLMInterface, LLMResponse

logger = logging.getLogger("skydiscover.llm")

_CLI_ENV_VARS_TO_REMOVE = (
    "CLAUDECODE",
    "CLAUDE_CODE_SESSION",
    "CLAUDE_SESSION_ID",
    "CLAUDE_SESSION",
    "CLAUDE_CONFIG_DIR",
)
_CLAUDE_MODEL_ALIASES = {"sonnet", "opus", "haiku"}


class ClaudeCLILLM(LLMInterface):
    """LLM backend that shells out to the local Claude CLI."""

    _semaphores: Dict[int, asyncio.Semaphore] = {}
    _call_counter = itertools.count(1)

    def __init__(self, model_cfg: Optional[LLMModelConfig] = None):
        self.model = model_cfg.name
        self.max_tokens = model_cfg.max_tokens
        self.timeout = model_cfg.timeout
        self.retries = model_cfg.retries
        self.retry_delay = model_cfg.retry_delay
        self.temperature = model_cfg.temperature
        self.top_p = model_cfg.top_p
        self.reasoning_effort = getattr(model_cfg, "reasoning_effort", None)
        self.cli_max_concurrency = max(1, int(getattr(model_cfg, "cli_max_concurrency", 10) or 10))

        if not hasattr(logger, "_initialized_claude_cli_models"):
            logger._initialized_claude_cli_models = set()
        model_label = self.model or "<claude-default>"
        if model_label not in logger._initialized_claude_cli_models:
            logger.info(f"Claude CLI LLM: {model_label}")
            logger._initialized_claude_cli_models.add(model_label)

    @classmethod
    def _get_semaphore(cls, concurrency: int) -> asyncio.Semaphore:
        if concurrency not in cls._semaphores:
            cls._semaphores[concurrency] = asyncio.Semaphore(concurrency)
        return cls._semaphores[concurrency]

    async def generate(
        self, system_message: str, messages: List[Dict[str, Any]], **kwargs
    ) -> LLMResponse:
        """Generate a text response via `claude -p`."""
        if kwargs.get("image_output"):
            raise NotImplementedError("Claude CLI backend does not support image_output")

        retries = kwargs.get("retries", self.retries)
        if retries is None:
            retries = 0
        retry_delay = kwargs.get("retry_delay", self.retry_delay)
        if retry_delay is None:
            retry_delay = 2
        timeout = kwargs.get("timeout", self.timeout)
        if timeout is None:
            timeout = 300

        prompt = self._linearize_messages(messages)
        cli_model = self._resolve_cli_model(kwargs.get("model", self.model))

        for attempt in range(retries + 1):
            try:
                async with self._get_semaphore(self.cli_max_concurrency):
                    text = await asyncio.to_thread(
                        self._run_cli,
                        system_message,
                        prompt,
                        cli_model,
                        timeout,
                        kwargs,
                    )
                return LLMResponse(text=text)
            except Exception as exc:
                if attempt >= retries:
                    raise
                logger.warning(
                    "Claude CLI error attempt %s/%s: %s, retrying...",
                    attempt + 1,
                    retries + 1,
                    exc,
                )
                await asyncio.sleep(retry_delay)

        raise RuntimeError("Claude CLI call exhausted retries without returning")

    def _run_cli(
        self,
        system_message: str,
        prompt: str,
        cli_model: Optional[str],
        timeout: int,
        kwargs: Dict[str, Any],
    ) -> str:
        env = os.environ.copy()
        for var in _CLI_ENV_VARS_TO_REMOVE:
            env.pop(var, None)

        cmd = ["claude", "-p", prompt]
        if system_message:
            cmd.extend(["--system-prompt", system_message])
        if cli_model:
            cmd.extend(["--model", cli_model])
        if self.reasoning_effort:
            cmd.extend(["--effort", self.reasoning_effort])
        if kwargs.get("output_format"):
            cmd.extend(["--output-format", kwargs["output_format"]])

        call_id = next(self._call_counter)
        redacted_cmd = ["claude", "-p", "<prompt>"]
        if system_message:
            redacted_cmd.extend(["--system-prompt", "<system>"])
        if cli_model:
            redacted_cmd.extend(["--model", cli_model])
        if self.reasoning_effort:
            redacted_cmd.extend(["--effort", self.reasoning_effort])
        logger.info(
            "Claude CLI call %s start: %s (prompt_chars=%s, system_chars=%s, timeout=%ss)",
            call_id,
            " ".join(redacted_cmd),
            len(prompt),
            len(system_message or ""),
            timeout,
        )

        start_time = time.perf_counter()
        try:
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=timeout,
                env=env,
            )
        except subprocess.TimeoutExpired as exc:
            elapsed = time.perf_counter() - start_time
            logger.error(
                "Claude CLI call %s timeout after %.2fs (success=false, stdout_chars=%s, stderr_chars=%s)",
                call_id,
                elapsed,
                len(exc.stdout or "") if exc.stdout else 0,
                len(exc.stderr or "") if exc.stderr else 0,
            )
            raise RuntimeError(f"Claude CLI timed out after {elapsed:.2f}s") from exc

        elapsed = time.perf_counter() - start_time
        stdout = (result.stdout or "").strip()
        stderr = (result.stderr or "").strip()
        stdout_preview = stdout.replace("\n", "\\n")[:240]
        stderr_preview = stderr.replace("\n", "\\n")[:240]

        logger.info(
            "Claude CLI call %s finish: returncode=%s success=%s elapsed=%.2fs stdout_chars=%s stderr_chars=%s stdout_preview=%r",
            call_id,
            result.returncode,
            result.returncode == 0 and bool(stdout),
            elapsed,
            len(stdout),
            len(stderr),
            stdout_preview,
        )
        if stderr:
            logger.info(
                "Claude CLI call %s stderr_preview=%r",
                call_id,
                stderr_preview,
            )

        if result.returncode != 0:
            raise RuntimeError(
                f"Claude CLI failed with return code {result.returncode}: {stderr[:500]}"
            )

        if not stdout:
            raise RuntimeError("Claude CLI returned empty stdout")
        return stdout

    def _resolve_cli_model(self, model_name: Optional[str]) -> Optional[str]:
        if not model_name:
            return None

        normalized = model_name.strip()
        if "/" in normalized:
            provider, _, bare_model = normalized.partition("/")
            if provider.lower() == "anthropic":
                return bare_model
            logger.warning(
                "Claude CLI backend ignoring non-Claude provider model '%s'; using CLI default model",
                normalized,
            )
            return None

        if normalized.startswith("claude-") or normalized in _CLAUDE_MODEL_ALIASES:
            return normalized

        logger.warning(
            "Claude CLI backend cannot guarantee model '%s'; using CLI default model",
            normalized,
        )
        return None

    def _linearize_messages(self, messages: List[Dict[str, Any]]) -> str:
        blocks: List[str] = []
        for msg in messages:
            role = str(msg.get("role", "user")).upper()
            content = self._stringify_content(msg.get("content", ""))
            if content:
                blocks.append(f"[{role}]\n{content}")
        return "\n\n".join(blocks).strip()

    def _stringify_content(self, content: Any) -> str:
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts: List[str] = []
            for item in content:
                if isinstance(item, str):
                    parts.append(item)
                elif isinstance(item, dict):
                    if item.get("type") == "text" and item.get("text"):
                        parts.append(str(item["text"]))
                    elif "content" in item:
                        parts.append(str(item["content"]))
            return "\n".join(part for part in parts if part)
        if content is None:
            return ""
        return str(content)

"""Tests for AdaEvolve automatic human-feedback advisory."""

import pytest

from skydiscover.context_builder.auto_feedback import (
    AutoHumanFeedbackAdvisor,
    GUIDANCE_HEADER,
    StagnationState,
)
from skydiscover.search.base_database import Program


def test_stagnation_detection_triggers_after_patience_without_delta():
    state = StagnationState(patience=3, min_delta=0.1, cooldown=10)

    state.update(0, 1.0)
    assert state.should_trigger(0) is False

    state.update(1, 1.05)
    assert state.should_trigger(1) is False

    state.update(2, 1.05)
    assert state.should_trigger(2) is False

    state.update(3, 1.05)
    assert state.should_trigger(3) is True


def test_stagnation_detection_resets_on_significant_improvement():
    state = StagnationState(patience=3, min_delta=0.1, cooldown=10)

    state.update(0, 1.0)
    state.update(1, 1.2)
    state.update(2, 1.2)
    state.update(3, 1.2)

    assert state.should_trigger(3) is False


def test_cooldown_prevents_repeat_trigger():
    state = StagnationState(patience=2, min_delta=0.01, cooldown=5)

    state.update(0, 1.0)
    state.update(2, 1.0)
    assert state.should_trigger(2) is True

    state.mark_triggered(2)
    state.update(3, 1.0)
    assert state.should_trigger(3) is False

    state.update(7, 1.0)
    assert state.should_trigger(7) is True


def test_max_active_iterations_limits_prompt_injection(tmp_path):
    advisor = AutoHumanFeedbackAdvisor(
        output_dir=str(tmp_path),
        max_active_iterations=2,
    )
    advisor.activate_feedback(5, "Try a different basis expansion.")

    prompt = {"system": "base", "user": "mutate"}
    out1 = advisor.apply_feedback(prompt.copy(), 6)
    out2 = advisor.apply_feedback(prompt.copy(), 7)
    out3 = advisor.apply_feedback(prompt.copy(), 8)

    assert GUIDANCE_HEADER in out1["system"]
    assert GUIDANCE_HEADER in out2["system"]
    assert GUIDANCE_HEADER not in out3["system"]


@pytest.mark.asyncio
async def test_claude_cli_failure_does_not_raise(tmp_path, monkeypatch):
    advisor = AutoHumanFeedbackAdvisor(output_dir=str(tmp_path))

    def fail_cli(prompt, system_prompt):
        raise RuntimeError("claude unavailable")

    monkeypatch.setattr(advisor, "_run_claude_cli", fail_cli)

    result = await advisor.generate_feedback(
        iteration=3,
        best_score=1.0,
        best_program=Program(
            id="best",
            solution="def solve(): pass",
            metrics={"combined_score": 1.0},
        ),
        evaluator_context="def evaluate(): pass",
        task_description="maximize score",
        database=object(),
    )

    assert result is None
    assert advisor.active_feedback == ""


def test_prompt_injection_contains_stagnation_guidance_header(tmp_path):
    advisor = AutoHumanFeedbackAdvisor(output_dir=str(tmp_path), max_active_iterations=1)
    advisor.activate_feedback(10, "### Strategy: Probe residual structure")

    prompt = advisor.apply_feedback({"system": "base", "user": "mutate"}, 11)

    assert "Human Guidance: Stagnation Breakthrough Strategy" in prompt["system"]
    assert "Use this guidance as strategic direction" in prompt["system"]

from __future__ import annotations

import importlib.util
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
BENCHMARK_DIR = ROOT / "benchmarks" / "physics" / "inverse_hamiltonian"


def _load_module(path: Path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_benchmark_assets_and_basis_load():
    evaluator = _load_module(BENCHMARK_DIR / "evaluator.py")
    assert len(evaluator.OPERATOR_BASIS) == 225
    assert evaluator.OPERATOR_BASIS[evaluator.YY01_INDEX] == "Y_0 Y_1"
    assert evaluator.PUBLIC_STATE.shape == (4096,)


def test_reference_program_passes_verifier():
    evaluator = _load_module(BENCHMARK_DIR / "evaluator.py")
    result = evaluator.evaluate(str(BENCHMARK_DIR / "reference_program.py"))
    assert result["combined_score"] > 0.99
    assert result["commutation_pass"] == 1.0
    assert result["public_state_pass"] == 1.0


def test_invalid_program_fails_cleanly(tmp_path):
    evaluator = _load_module(BENCHMARK_DIR / "evaluator.py")
    bad_program = tmp_path / "bad_program.py"
    bad_program.write_text("def answer():\n    return [0.0, 1.0]\n")
    result = evaluator.evaluate(str(bad_program))
    assert result["combined_score"] == 0.0
    assert "error" in result

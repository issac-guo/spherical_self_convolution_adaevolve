import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt


METRIC_KEYS = ("combined_score", "accuracy_score", "analytical_score")


def find_iteration_stats_file(base_dir: Path) -> Path:
    """Auto-discover the newest AdaEvolve iteration stats file."""
    output_dir = base_dir / "outputs"
    candidates = sorted(output_dir.glob("*/adaevolve_iteration_stats_*.jsonl"))
    if not candidates:
        raise FileNotFoundError(f"No iteration stats JSONL found under: {output_dir}")
    return max(candidates, key=lambda path: path.stat().st_mtime)


def collect_scores(stats_path: Path) -> dict[str, list[float]]:
    scores = {"iteration": []}
    for key in METRIC_KEYS:
        scores[key] = []

    with stats_path.open("r", encoding="utf-8") as file:
        for line in file:
            if not line.strip():
                continue

            data = json.loads(line)
            metrics = data.get("global", {}).get("best_program", {}).get("metrics", {})
            if not all(key in metrics for key in METRIC_KEYS):
                continue

            scores["iteration"].append(data["iteration"])
            for key in METRIC_KEYS:
                scores[key].append(metrics[key])

    return scores


def plot_scores(scores: dict[str, list[float]], output_path: Path) -> None:
    if not scores["iteration"]:
        raise ValueError("No valid iteration data found.")

    plt.figure(figsize=(15, 9))
    plt.plot(
        scores["iteration"],
        scores["combined_score"],
        linewidth=2,
        color="#1f77b4",
        label="combined_score",
    )
    plt.plot(
        scores["iteration"],
        scores["accuracy_score"],
        linewidth=2,
        color="#ff7f0e",
        label="accuracy_score",
    )
    plt.plot(
        scores["iteration"],
        scores["analytical_score"],
        linewidth=2,
        color="#2ca02c",
        label="analytical_score",
    )

    plt.xlabel("Iteration")
    plt.ylabel("Score")
    plt.title("Spherical Self-Convolution Analytical - Scores over Iterations")
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=100)
    plt.close()


def main() -> None:
    script_dir = Path(__file__).resolve().parent

    parser = argparse.ArgumentParser(
        description="Plot AdaEvolve metric scores over iterations from JSONL stats."
    )
    parser.add_argument(
        "--stats-file",
        type=Path,
        default=None,
        help="Path to adaevolve_iteration_stats_*.jsonl. Auto-detected from outputs/ if omitted.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output image path. Defaults to score_metrics_over_iterations.png next to the stats file.",
    )
    args = parser.parse_args()

    stats_path = args.stats_file or find_iteration_stats_file(script_dir)
    output_path = args.output or stats_path.parent / "score_metrics_over_iterations.png"

    scores = collect_scores(stats_path)
    plot_scores(scores, output_path)
    print(f"Saved plot to: {output_path}")


if __name__ == "__main__":
    main()

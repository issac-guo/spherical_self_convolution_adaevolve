import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt


METRIC_KEYS = ("combined_score", "accuracy_score", "analytical_score")


def extract_checkpoint_number(path: Path) -> int:
    prefix = "checkpoint_"
    if not path.name.startswith(prefix):
        raise ValueError(f"Unexpected checkpoint directory name: {path.name}")
    return int(path.name[len(prefix) :])


def find_checkpoints_dir(base_dir: Path) -> Path:
    """Auto-discover checkpoints directory under outputs/<run>/checkpoints/."""
    output_dir = base_dir / "outputs"
    if output_dir.is_dir():
        for run_dir in sorted(output_dir.iterdir(), key=lambda path: path.stat().st_mtime, reverse=True):
            ckpt = run_dir / "checkpoints"
            if ckpt.is_dir():
                return ckpt
    return base_dir


def collect_scores(checkpoints_dir: Path) -> dict[str, list[float]]:
    scores = {"checkpoint": []}
    for key in METRIC_KEYS:
        scores[key] = []

    checkpoint_dirs = sorted(
        (
            path
            for path in checkpoints_dir.iterdir()
            if path.is_dir() and path.name.startswith("checkpoint_")
        ),
        key=extract_checkpoint_number,
    )

    for checkpoint_dir in checkpoint_dirs:
        info_path = checkpoint_dir / "best_program_info.json"
        if not info_path.exists():
            continue

        with info_path.open("r", encoding="utf-8") as file:
            data = json.load(file)

        metrics = data.get("metrics", {})
        if not all(key in metrics for key in METRIC_KEYS):
            continue

        scores["checkpoint"].append(extract_checkpoint_number(checkpoint_dir))
        for key in METRIC_KEYS:
            scores[key].append(metrics[key])

    return scores


def plot_scores(scores: dict[str, list[float]], output_path: Path) -> None:
    if not scores["checkpoint"]:
        raise ValueError("No valid checkpoint data found.")

    plt.figure(figsize=(12, 6))
    plt.plot(
        scores["checkpoint"],
        scores["combined_score"],
        marker="o",
        linewidth=2,
        color="#1f77b4",
        label="combined_score",
    )
    plt.plot(
        scores["checkpoint"],
        scores["accuracy_score"],
        marker="s",
        linewidth=2,
        color="#ff7f0e",
        label="accuracy_score",
    )
    plt.plot(
        scores["checkpoint"],
        scores["analytical_score"],
        marker="^",
        linewidth=2,
        color="#2ca02c",
        label="analytical_score",
    )

    plt.xlabel("Checkpoint")
    plt.ylabel("Score")
    plt.title("Best Program Scores Across Checkpoints")
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def main() -> None:
    script_dir = Path(__file__).resolve().parent

    parser = argparse.ArgumentParser(
        description="Plot checkpoint scores from best_program_info.json files."
    )
    parser.add_argument(
        "--checkpoints-dir",
        type=Path,
        default=None,
        help="Directory containing checkpoint_* folders. Auto-detected from outputs/ if omitted.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output image path. Defaults to checkpoint_scores.png next to the data.",
    )
    args = parser.parse_args()

    if args.checkpoints_dir is not None:
        checkpoints_dir = args.checkpoints_dir
    else:
        checkpoints_dir = find_checkpoints_dir(script_dir)

    if not checkpoints_dir.is_dir():
        print(f"Error: checkpoints directory not found: {checkpoints_dir}")
        return

    output_path = args.output or checkpoints_dir.parent / "checkpoint_scores.png"

    scores = collect_scores(checkpoints_dir)
    plot_scores(scores, output_path)
    print(f"Saved plot to: {output_path}")


if __name__ == "__main__":
    main()

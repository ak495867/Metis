import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from metis.runner import BenchmarkResult


def write_report(result: BenchmarkResult, output: Path | None = None) -> Path:
    directory = output or result.config.output
    directory.mkdir(parents=True, exist_ok=True)
    payload = {
        "project": "Metis",
        "config": result.config.as_dict(),
        "summary": result.summary,
    }
    (directory / "summary.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )
    for name, strategy_result in result.strategies.items():
        _write_strategy_csv(directory, name, strategy_result.accuracy_matrix)
        _write_events(directory, name, strategy_result.task_events)
        _write_plot(directory, name, strategy_result.accuracy_matrix)
    _write_comparison(directory, result)
    return directory


def _write_strategy_csv(directory: Path, name: str, matrix: np.ndarray) -> None:
    path = directory / f"accuracy_matrix_{name}.csv"
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            ["evaluation_task"]
            + [f"after_task_{index}" for index in range(matrix.shape[1])]
        )
        for index, row in enumerate(matrix):
            writer.writerow([index] + [f"{value:.8f}" for value in row])


def _write_events(directory: Path, name: str, events: list[dict[str, object]]) -> None:
    path = directory / f"events_{name}.json"
    path.write_text(json.dumps(events, indent=2), encoding="utf-8")


def _write_plot(directory: Path, name: str, matrix: np.ndarray) -> None:
    figure, axis = plt.subplots(figsize=(8, 6))
    image = axis.imshow(matrix, vmin=0.0, vmax=1.0, cmap="viridis", aspect="auto")
    axis.set_title(f"Metis accuracy matrix: {name}")
    axis.set_xlabel("Evaluation stage after task")
    axis.set_ylabel("Task evaluated")
    axis.set_xticks(range(matrix.shape[1]))
    axis.set_yticks(range(matrix.shape[0]))
    figure.colorbar(image, ax=axis, label="Accuracy")
    figure.tight_layout()
    figure.savefig(directory / f"accuracy_matrix_{name}.png", dpi=160)
    plt.close(figure)


def _write_comparison(directory: Path, result: BenchmarkResult) -> None:
    path = directory / "comparison.csv"
    fields = [
        "strategy",
        "average_accuracy",
        "mean_forgetting",
        "mean_forward_transfer",
        "mean_backward_transfer",
        "mean_recovery",
        "expected_calibration_error",
        "failure_labels",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for name, summary in result.summary.items():
            row = {field: summary.get(field) for field in fields}
            row["strategy"] = name
            row["failure_labels"] = ";".join(summary["failure_labels"])
            writer.writerow(row)

from dataclasses import dataclass

import numpy as np

from metis.config import BenchmarkConfig
from metis.core.data import TaskDataset, TaskStream
from metis.core.metrics import accuracy, compute_summary
from metis.core.strategies import Strategy, make_strategy


@dataclass
class StrategyResult:
    name: str
    accuracy_matrix: np.ndarray
    summary: dict[str, object]
    task_events: list[dict[str, object]]


@dataclass
class BenchmarkResult:
    config: BenchmarkConfig
    summary: dict[str, dict[str, object]]
    strategies: dict[str, StrategyResult]


def evaluate_strategy(
    strategy: Strategy, tasks: list[TaskDataset]
) -> tuple[np.ndarray, list[list[np.ndarray]], list[list[np.ndarray]]]:
    count = len(tasks)
    matrix = np.full((count, count), np.nan, dtype=np.float64)
    probability_history: list[list[np.ndarray]] = [[] for _ in range(count)]
    target_history: list[list[np.ndarray]] = [[] for _ in range(count)]
    for stage in range(count):
        for task_id, task in enumerate(tasks):
            probabilities = strategy.probabilities(task.test_x, task_id)
            predictions = probabilities.argmax(axis=1)
            matrix[task_id, stage] = accuracy(task.test_y, predictions)
            probability_history[task_id].append(probabilities)
            target_history[task_id].append(task.test_y)
    return matrix, probability_history, target_history


def run_strategy(
    config: BenchmarkConfig, tasks: list[TaskDataset], name: str, seed: int
) -> StrategyResult:
    strategy = make_strategy(name, config, seed)
    count = len(tasks)
    matrix = np.full((count, count), np.nan, dtype=np.float64)
    final_probabilities: list[np.ndarray] = []
    final_targets: list[np.ndarray] = []
    events = []
    for stage, task in enumerate(tasks):
        train_stats = strategy.train_task(task)
        for task_id, evaluation_task in enumerate(tasks):
            probabilities = strategy.probabilities(evaluation_task.test_x, task_id)
            predictions = probabilities.argmax(axis=1)
            matrix[task_id, stage] = accuracy(evaluation_task.test_y, predictions)
            if stage == count - 1:
                final_probabilities.append(probabilities)
                final_targets.append(evaluation_task.test_y)
        events.append(
            {
                "stage": stage,
                "task_id": task.task_id,
                "classes": list(task.class_ids),
                "train_loss": train_stats["loss"],
                "train_loss_min": train_stats["loss_min"],
                "train_loss_max": train_stats["loss_max"],
                "accuracy_on_new_task": float(matrix[stage, stage]),
                "previous_task_average": (
                    float(np.nanmean(matrix[:stage, stage])) if stage else None
                ),
            }
        )
    summary = compute_summary(
        matrix, final_probabilities, final_targets, config.classes_per_task
    )
    summary["strategy"] = name
    return StrategyResult(name, matrix, summary, events)


def run_benchmark(config: BenchmarkConfig) -> BenchmarkResult:
    stream = TaskStream(config)
    tasks = list(stream)
    strategy_results = {}
    summary = {}
    for index, name in enumerate(config.strategies):
        result = run_strategy(config, tasks, name, config.seed + index * 1009)
        strategy_results[name] = result
        summary[name] = result.summary
    return BenchmarkResult(config, summary, strategy_results)

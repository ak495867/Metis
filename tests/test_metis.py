import numpy as np

from metis.config import BenchmarkConfig
from metis.core.data import TaskStream
from metis.core.metrics import expected_calibration_error
from metis.runner import run_benchmark


def test_task_stream_is_deterministic() -> None:
    config = BenchmarkConfig(tasks=3, train_size=20, test_size=10)
    first = list(TaskStream(config))
    second = list(TaskStream(config))
    for left, right in zip(first, second, strict=True):
        assert np.array_equal(left.train_x, right.train_x)
        assert np.array_equal(left.train_y, right.train_y)
        assert np.array_equal(left.test_x, right.test_x)
        assert np.array_equal(left.test_y, right.test_y)


def test_benchmark_produces_complete_result() -> None:
    config = BenchmarkConfig(
        strategies=("naive", "replay", "ewc", "adapter"),
        tasks=3,
        epochs=2,
        train_size=24,
        test_size=12,
        batch_size=12,
    )
    result = run_benchmark(config)
    assert set(result.summary) == {"naive", "replay", "ewc", "adapter"}
    for strategy_result in result.strategies.values():
        assert strategy_result.accuracy_matrix.shape == (3, 3)
        assert np.isfinite(strategy_result.accuracy_matrix).all()
        assert len(strategy_result.task_events) == 3


def test_perfect_calibration_has_zero_error() -> None:
    probabilities = np.eye(3)
    targets = np.array([0, 1, 2])
    assert expected_calibration_error(probabilities, targets) == 0.0

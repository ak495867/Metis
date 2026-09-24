from dataclasses import dataclass

import numpy as np

from metis.config import BenchmarkConfig


@dataclass(frozen=True)
class TaskDataset:
    task_id: int
    train_x: np.ndarray
    train_y: np.ndarray
    test_x: np.ndarray
    test_y: np.ndarray
    class_ids: tuple[int, ...]


class TaskStream:
    def __init__(self, config: BenchmarkConfig) -> None:
        self.config = config
        self.rng = np.random.default_rng(config.seed)
        self._centers = self._make_centers()
        self._tasks = tuple(self._make_task(task_id) for task_id in range(config.tasks))

    def _make_centers(self) -> np.ndarray:
        total = self.config.num_classes
        centers = self.rng.normal(0.0, 1.0, size=(total, self.config.input_dim))
        centers = centers / np.maximum(
            np.linalg.norm(centers, axis=1, keepdims=True), 1e-8
        )
        scale = 3.0 if self.config.scenario == "class_incremental" else 2.2
        return centers * scale

    def _task_transform(self, task_id: int, x: np.ndarray) -> np.ndarray:
        if self.config.scenario == "domain_shift":
            angle = 0.24 * task_id
            first = x[:, 0].copy()
            second = x[:, 1].copy()
            x[:, 0] = first * np.cos(angle) - second * np.sin(angle)
            x[:, 1] = first * np.sin(angle) + second * np.cos(angle)
            x = x + np.sin(task_id + 1) * self.config.drift_strength
        elif self.config.scenario == "concept_drift":
            x = x.copy()
            shift = self.config.drift_strength * task_id
            x[:, 0] += shift
            x[:, 1] -= shift * 0.7
            x[:, 2:] *= 1.0 + 0.05 * task_id
        elif self.config.scenario == "rehearsal_stress":
            x = x.copy()
            x[:, : self.config.input_dim // 2] *= 1.0 + 0.15 * task_id
            x[:, self.config.input_dim // 2 :] += 0.2 * task_id
        return x

    def _sample_split(
        self, task_id: int, size: int, noise: float
    ) -> tuple[np.ndarray, np.ndarray]:
        start = task_id * self.config.classes_per_task
        classes = np.arange(start, start + self.config.classes_per_task)
        labels = self.rng.choice(classes, size=size, replace=True)
        x = self._centers[labels] + self.rng.normal(
            0.0, noise, size=(size, self.config.input_dim)
        )
        x = self._task_transform(task_id, x)
        order = self.rng.permutation(size)
        return x[order].astype(np.float64), labels[order].astype(np.int64)

    def _make_task(self, task_id: int) -> TaskDataset:
        train_noise = 0.78 if self.config.scenario != "rehearsal_stress" else 0.9
        test_noise = train_noise * 1.05
        train_x, train_y = self._sample_split(
            task_id, self.config.train_size, train_noise
        )
        test_x, test_y = self._sample_split(task_id, self.config.test_size, test_noise)
        start = task_id * self.config.classes_per_task
        class_ids = tuple(range(start, start + self.config.classes_per_task))
        return TaskDataset(task_id, train_x, train_y, test_x, test_y, class_ids)

    def __len__(self) -> int:
        return len(self._tasks)

    def __getitem__(self, index: int) -> TaskDataset:
        return self._tasks[index]

    def __iter__(self):
        return iter(self._tasks)

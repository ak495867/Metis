from dataclasses import dataclass

import numpy as np

from metis.config import BenchmarkConfig
from metis.core.data import TaskDataset
from metis.core.models import AdapterClassifier, SoftmaxClassifier


@dataclass
class StrategyState:
    seen_x: np.ndarray | None = None
    seen_y: np.ndarray | None = None
    anchor_weights: np.ndarray | None = None
    anchor_bias: np.ndarray | None = None
    importance_weights: np.ndarray | None = None
    importance_bias: np.ndarray | None = None


class Strategy:
    name = "base"

    def __init__(self, config: BenchmarkConfig, seed: int) -> None:
        self.config = config
        self.rng = np.random.default_rng(seed)
        self.model = SoftmaxClassifier(config.input_dim, config.num_classes, seed)
        self.state = StrategyState()

    def _batches(self, x: np.ndarray, y: np.ndarray):
        order = self.rng.permutation(len(y))
        size = self.config.batch_size
        for start in range(0, len(y), size):
            indexes = order[start : start + size]
            yield x[indexes], y[indexes]

    def _fit_epoch(self, x: np.ndarray, y: np.ndarray) -> float:
        losses = []
        for batch_x, batch_y in self._batches(x, y):
            grad_w, grad_b, loss = self.model.gradients(batch_x, batch_y)
            self.model.apply_gradients(grad_w, grad_b, self.config.learning_rate)
            losses.append(loss)
        return float(np.mean(losses)) if losses else 0.0

    def train_task(self, task: TaskDataset) -> dict[str, float]:
        losses = [
            self._fit_epoch(task.train_x, task.train_y)
            for _ in range(self.config.epochs)
        ]
        self._update_state(task)
        return {"loss": losses[-1], "loss_min": min(losses), "loss_max": max(losses)}

    def _update_state(self, task: TaskDataset) -> None:
        return None

    def probabilities(self, x: np.ndarray, task_id: int) -> np.ndarray:
        return self.model.probabilities(x)


class NaiveStrategy(Strategy):
    name = "naive"


class ReplayStrategy(Strategy):
    name = "replay"

    def train_task(self, task: TaskDataset) -> dict[str, float]:
        x = task.train_x
        y = task.train_y
        if self.state.seen_x is not None:
            replay_size = min(self.config.replay_batch_size, len(self.state.seen_y))
            indexes = self.rng.choice(
                len(self.state.seen_y), size=replay_size, replace=False
            )
            x = np.concatenate([x, self.state.seen_x[indexes]])
            y = np.concatenate([y, self.state.seen_y[indexes]])
        losses = [self._fit_epoch(x, y) for _ in range(self.config.epochs)]
        self._update_state(task)
        return {
            "loss": losses[-1],
            "loss_min": min(losses),
            "loss_max": max(losses),
            "replay_size": float(len(x) - len(task.train_y)),
        }

    def _update_state(self, task: TaskDataset) -> None:
        if self.state.seen_x is None:
            combined_x = task.train_x
            combined_y = task.train_y
        else:
            combined_x = np.concatenate([self.state.seen_x, task.train_x])
            combined_y = np.concatenate([self.state.seen_y, task.train_y])
        capacity = min(self.config.replay_capacity, len(combined_y))
        indexes = self.rng.choice(len(combined_y), size=capacity, replace=False)
        self.state.seen_x = combined_x[indexes].copy()
        self.state.seen_y = combined_y[indexes].copy()


class EWCStrategy(Strategy):
    name = "ewc"

    def train_task(self, task: TaskDataset) -> dict[str, float]:
        losses = []
        for _ in range(self.config.epochs):
            epoch_losses = []
            for batch_x, batch_y in self._batches(task.train_x, task.train_y):
                grad_w, grad_b, loss = self.model.gradients(batch_x, batch_y)
                penalty_w, penalty_b = self._penalty_gradients()
                self.model.apply_gradients(
                    grad_w + self.config.ewc_lambda * penalty_w,
                    grad_b + self.config.ewc_lambda * penalty_b,
                    self.config.learning_rate,
                )
                epoch_losses.append(loss)
            losses.append(float(np.mean(epoch_losses)))
        self._update_fisher(task)
        return {"loss": losses[-1], "loss_min": min(losses), "loss_max": max(losses)}

    def _penalty_gradients(self) -> tuple[np.ndarray, np.ndarray]:
        if self.state.anchor_weights is None:
            return np.zeros_like(self.model.weights), np.zeros_like(self.model.bias)
        grad_w = self.state.importance_weights * (
            self.model.weights - self.state.anchor_weights
        )
        grad_b = self.state.importance_bias * (self.model.bias - self.state.anchor_bias)
        return grad_w, grad_b

    def _update_fisher(self, task: TaskDataset) -> None:
        grad_w, grad_b, _ = self.model.gradients(task.train_x, task.train_y)
        fisher_w = grad_w**2
        fisher_b = grad_b**2
        if self.state.importance_weights is None:
            importance_w = fisher_w
            importance_b = fisher_b
        else:
            decay = self.config.ewc_decay
            importance_w = (
                decay * self.state.importance_weights + (1 - decay) * fisher_w
            )
            importance_b = decay * self.state.importance_bias + (1 - decay) * fisher_b
        self.state.anchor_weights = self.model.weights.copy()
        self.state.anchor_bias = self.model.bias.copy()
        self.state.importance_weights = importance_w
        self.state.importance_bias = importance_b


class AdapterStrategy(Strategy):
    name = "adapter"

    def __init__(self, config: BenchmarkConfig, seed: int) -> None:
        self.config = config
        self.rng = np.random.default_rng(seed)
        self.model = AdapterClassifier(
            config.input_dim, config.num_classes, config.tasks, seed
        )
        self.state = StrategyState()

    def _fit_epoch(self, task: TaskDataset) -> float:
        losses = []
        for batch_x, batch_y in self._batches(task.train_x, task.train_y):
            grad_w, grad_b, loss = self.model.gradients_for_task(
                batch_x, batch_y, task.task_id
            )
            self.model.apply_adapter_gradients(
                task.task_id, grad_w, grad_b, self.config.learning_rate
            )
            losses.append(loss)
        return float(np.mean(losses)) if losses else 0.0

    def train_task(self, task: TaskDataset) -> dict[str, float]:
        losses = [self._fit_epoch(task) for _ in range(self.config.epochs)]
        return {"loss": losses[-1], "loss_min": min(losses), "loss_max": max(losses)}

    def probabilities(self, x: np.ndarray, task_id: int) -> np.ndarray:
        return self.model.probabilities_for_task(x, task_id)


def make_strategy(name: str, config: BenchmarkConfig, seed: int) -> Strategy:
    strategies = {
        "naive": NaiveStrategy,
        "replay": ReplayStrategy,
        "ewc": EWCStrategy,
        "adapter": AdapterStrategy,
    }
    return strategies[name](config, seed)

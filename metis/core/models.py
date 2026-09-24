from dataclasses import dataclass

import numpy as np


@dataclass
class ModelSnapshot:
    weights: np.ndarray
    bias: np.ndarray


class SoftmaxClassifier:
    def __init__(self, input_dim: int, num_classes: int, seed: int) -> None:
        rng = np.random.default_rng(seed)
        self.input_dim = input_dim
        self.num_classes = num_classes
        self.weights = rng.normal(0.0, 0.04, size=(input_dim, num_classes))
        self.bias = np.zeros(num_classes, dtype=np.float64)

    def logits(self, x: np.ndarray) -> np.ndarray:
        return x @ self.weights + self.bias

    def probabilities(self, x: np.ndarray) -> np.ndarray:
        values = self.logits(x)
        values = values - values.max(axis=1, keepdims=True)
        exponent = np.exp(np.clip(values, -40.0, 40.0))
        return exponent / exponent.sum(axis=1, keepdims=True)

    def predict(self, x: np.ndarray) -> np.ndarray:
        return self.probabilities(x).argmax(axis=1)

    def gradients(
        self, x: np.ndarray, y: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, float]:
        probs = self.probabilities(x)
        count = len(y)
        error = probs.copy()
        error[np.arange(count), y] -= 1.0
        grad_weights = x.T @ error / count
        grad_bias = error.mean(axis=0)
        loss = -np.log(np.clip(probs[np.arange(count), y], 1e-12, 1.0)).mean()
        return grad_weights, grad_bias, float(loss)

    def apply_gradients(
        self, grad_weights: np.ndarray, grad_bias: np.ndarray, rate: float
    ) -> None:
        self.weights -= rate * grad_weights
        self.bias -= rate * grad_bias

    def snapshot(self) -> ModelSnapshot:
        return ModelSnapshot(self.weights.copy(), self.bias.copy())

    def restore(self, snapshot: ModelSnapshot) -> None:
        self.weights = snapshot.weights.copy()
        self.bias = snapshot.bias.copy()

    def parameter_vector(self) -> np.ndarray:
        return np.concatenate([self.weights.ravel(), self.bias])

    def set_parameter_vector(self, vector: np.ndarray) -> None:
        weight_count = self.input_dim * self.num_classes
        self.weights = (
            vector[:weight_count].reshape(self.input_dim, self.num_classes).copy()
        )
        self.bias = vector[weight_count:].copy()


class AdapterClassifier(SoftmaxClassifier):
    def __init__(self, input_dim: int, num_classes: int, tasks: int, seed: int) -> None:
        super().__init__(input_dim, num_classes, seed)
        rng = np.random.default_rng(seed + 17)
        self.adapter_weights = rng.normal(
            0.0, 0.01, size=(tasks, input_dim, num_classes)
        )
        self.adapter_bias = np.zeros((tasks, num_classes), dtype=np.float64)

    def logits_for_task(self, x: np.ndarray, task_id: int) -> np.ndarray:
        return (
            x @ (self.weights + self.adapter_weights[task_id])
            + self.bias
            + self.adapter_bias[task_id]
        )

    def probabilities_for_task(self, x: np.ndarray, task_id: int) -> np.ndarray:
        values = self.logits_for_task(x, task_id)
        values = values - values.max(axis=1, keepdims=True)
        exponent = np.exp(np.clip(values, -40.0, 40.0))
        return exponent / exponent.sum(axis=1, keepdims=True)

    def gradients_for_task(
        self, x: np.ndarray, y: np.ndarray, task_id: int
    ) -> tuple[np.ndarray, np.ndarray, float]:
        probs = self.probabilities_for_task(x, task_id)
        count = len(y)
        error = probs.copy()
        error[np.arange(count), y] -= 1.0
        effective = self.weights + self.adapter_weights[task_id]
        grad_weights = x.T @ error / count
        grad_bias = error.mean(axis=0)
        loss = -np.log(np.clip(probs[np.arange(count), y], 1e-12, 1.0)).mean()
        self._last_adapter_gradient = (x.T @ error / count, grad_bias, effective)
        return grad_weights, grad_bias, float(loss)

    def apply_adapter_gradients(
        self, task_id: int, grad_weights: np.ndarray, grad_bias: np.ndarray, rate: float
    ) -> None:
        self.adapter_weights[task_id] -= rate * grad_weights
        self.adapter_bias[task_id] -= rate * grad_bias

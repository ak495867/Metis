import numpy as np


def accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(y_true == y_pred))


def entropy(probabilities: np.ndarray) -> float:
    values = np.clip(probabilities, 1e-12, 1.0)
    return float(np.mean(-np.sum(values * np.log(values), axis=1)))


def expected_calibration_error(
    probabilities: np.ndarray, targets: np.ndarray, bins: int = 10
) -> float:
    confidences = probabilities.max(axis=1)
    predictions = probabilities.argmax(axis=1)
    correct = predictions == targets
    edges = np.linspace(0.0, 1.0, bins + 1)
    score = 0.0
    for index in range(bins):
        lower = edges[index]
        upper = edges[index + 1]
        mask = (confidences >= lower) & (
            confidences <= upper if index == bins - 1 else confidences < upper
        )
        if np.any(mask):
            score += np.mean(mask) * abs(
                np.mean(confidences[mask]) - np.mean(correct[mask])
            )
    return float(score)


def compute_summary(
    matrix: np.ndarray,
    final_probabilities: list[np.ndarray],
    final_targets: list[np.ndarray],
    classes_per_task: int,
) -> dict[str, float | list[float]]:
    tasks = matrix.shape[0]
    final_accuracy = matrix[:, -1]
    diagonal = np.diag(matrix)
    forgetting = []
    for task_id in range(tasks):
        post_learning = matrix[task_id, task_id:]
        forgetting.append(float(np.nanmax(post_learning) - final_accuracy[task_id]))
    transfer_values = []
    for task_id in range(1, tasks):
        transfer_values.append(
            float(matrix[task_id - 1, task_id] - 1.0 / (task_id * classes_per_task))
        )
    backward_values = [float(final_accuracy[i] - diagonal[i]) for i in range(tasks - 1)]
    recovery_values = []
    for task_id in range(tasks):
        post_learning = matrix[task_id, task_id:]
        peak = float(np.nanmax(post_learning))
        recovery_values.append(float(final_accuracy[task_id] - peak))
    all_probabilities = np.concatenate(final_probabilities)
    all_targets = np.concatenate(final_targets)
    mean_forgetting = float(np.mean(forgetting))
    mean_forward = float(np.mean(transfer_values)) if transfer_values else 0.0
    mean_backward = float(np.mean(backward_values)) if backward_values else 0.0
    mean_recovery = float(np.mean(recovery_values))
    final_entropy = entropy(all_probabilities)
    final_ece = expected_calibration_error(all_probabilities, all_targets)
    labels = classify_failures(
        mean_forgetting, mean_forward, mean_backward, mean_recovery, final_ece
    )
    return {
        "average_accuracy": float(np.mean(final_accuracy)),
        "final_accuracy": [float(value) for value in final_accuracy],
        "forgetting_by_task": forgetting,
        "mean_forgetting": mean_forgetting,
        "forward_transfer_by_task": transfer_values,
        "mean_forward_transfer": mean_forward,
        "backward_transfer_by_task": backward_values,
        "mean_backward_transfer": mean_backward,
        "recovery_by_task": recovery_values,
        "mean_recovery": mean_recovery,
        "final_entropy": final_entropy,
        "expected_calibration_error": final_ece,
        "failure_labels": labels,
    }


def classify_failures(
    mean_forgetting: float,
    mean_forward: float,
    mean_backward: float,
    mean_recovery: float,
    calibration_error: float,
) -> list[str]:
    labels = []
    if mean_forgetting >= 0.2:
        labels.append("catastrophic_forgetting")
    if mean_forward <= -0.08:
        labels.append("weak_forward_transfer")
    if mean_backward <= -0.12:
        labels.append("negative_backward_transfer")
    if mean_recovery <= -0.15:
        labels.append("poor_recovery")
    if calibration_error >= 0.15:
        labels.append("calibration_failure")
    if not labels:
        labels.append("healthy_retention")
    return labels

# Metis

Metis is a Python benchmark and observability framework for studying failure modes in continual learning. It evaluates sequential task training under controlled distribution shifts and reports forgetting, forward transfer, backward transfer, recovery, calibration, and drift indicators.

The included benchmark is self-contained and deterministic. It uses synthetic task streams so the repository can be cloned and executed without downloading datasets. The generator produces class-incremental, domain-shift, rehearsal-stress, and concept-drift scenarios. The framework is designed so additional datasets and models can be added through small protocol-compatible modules.

## Features

| Area | Included capability |
| --- | --- |
| Task streams | Class-incremental, domain-shift, concept-drift, and rehearsal-stress scenarios |
| Strategies | Naive sequential learning, experience replay, elastic weight consolidation, and adapter-style isolation |
| Metrics | Accuracy matrix, average accuracy, forgetting, backward transfer, forward transfer, recovery, entropy, and expected calibration error |
| Observatory | Per-task results, event timeline, failure labels, and machine-readable summaries |
| Reports | JSON, CSV, and PNG artifacts generated from one command |
| Reproducibility | Seeded configuration and stable NumPy-based training |
| Extensibility | Protocol-oriented data, model, strategy, metric, and report layers |

## Installation

```bash
git clone https://github.com/ak495867/Metis.git
cd Metis
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
```

## Quick start

Run the default benchmark:

```bash
metis run --output results/default
```

Run a smaller benchmark for a fast smoke test:

```bash
metis run --scenario concept_drift --strategies naive replay --tasks 4 --epochs 8 --seed 7 --output results/smoke
```

Inspect the generated artifacts:

```text
results/smoke/
├── summary.json
├── task_results.csv
├── accuracy_matrix.csv
└── accuracy_matrix.png
```

## Python API

```python
from metis.config import BenchmarkConfig
from metis.runner import run_benchmark

config = BenchmarkConfig(
    scenario="domain_shift",
    strategies=("naive", "replay", "ewc", "adapter"),
    tasks=5,
    epochs=15,
    seed=42,
)
result = run_benchmark(config)
print(result.summary["replay"]["average_accuracy"])
```

## Benchmark interpretation

Metis records the complete accuracy matrix for each strategy. The row index is the task used for evaluation, and the column index is the task after which the evaluation occurred. The diagonal represents immediate task performance. Drops in earlier-task accuracy after later tasks quantify forgetting. Performance on future tasks before their training quantifies forward transfer, while performance on past tasks after later training quantifies backward transfer.

The observatory also emits failure labels. A run can be labeled `catastrophic_forgetting`, `poor_adaptation`, `unstable_training`, `calibration_failure`, `weak_forward_transfer`, or `healthy_retention` using configurable thresholds.

## Configuration

The CLI accepts the following primary options:

| Option | Description | Default |
| --- | --- | --- |
| `--scenario` | Task-stream scenario | `class_incremental` |
| `--strategies` | Space-separated strategy names | `naive replay ewc adapter` |
| `--tasks` | Number of sequential tasks | `6` |
| `--epochs` | Training epochs per task | `20` |
| `--seed` | Random seed | `42` |
| `--output` | Artifact directory | `results/run` |
| `--input-dim` | Feature dimension | `12` |
| `--classes-per-task` | Classes introduced per task | `2` |
| `--train-size` | Training samples per task | `240` |
| `--test-size` | Test samples per task | `120` |

## Development

Run the test suite with:

```bash
python -m pytest
```

Run static checks with:

```bash
ruff check .
```

Metis intentionally keeps the implementation dependency-light. NumPy powers the model and training loop, while Matplotlib is used only for report figures.

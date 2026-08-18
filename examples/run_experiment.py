from pathlib import Path

from metis.config import BenchmarkConfig
from metis.report import write_report
from metis.runner import run_benchmark

config = BenchmarkConfig(
    scenario="domain_shift",
    strategies=("naive", "replay", "ewc", "adapter"),
    tasks=5,
    epochs=12,
    seed=42,
    output=Path("results/example"),
)

result = run_benchmark(config)
write_report(result)

for strategy, summary in result.summary.items():
    print(strategy, summary["average_accuracy"], summary["failure_labels"])

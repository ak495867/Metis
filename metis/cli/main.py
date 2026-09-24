import argparse
from pathlib import Path

from metis.config import SCENARIOS, STRATEGIES, BenchmarkConfig
from metis.report import write_report
from metis.runner import run_benchmark


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="metis", description="Continual Learning Failure Observatory"
    )
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="run a continual-learning benchmark")
    run.add_argument("--scenario", choices=SCENARIOS, default="class_incremental")
    run.add_argument(
        "--strategies", nargs="+", choices=STRATEGIES, default=list(STRATEGIES)
    )
    run.add_argument("--tasks", type=int, default=6)
    run.add_argument("--epochs", type=int, default=20)
    run.add_argument("--seed", type=int, default=42)
    run.add_argument("--input-dim", type=int, default=12)
    run.add_argument("--classes-per-task", type=int, default=2)
    run.add_argument("--train-size", type=int, default=240)
    run.add_argument("--test-size", type=int, default=120)
    run.add_argument("--batch-size", type=int, default=64)
    run.add_argument("--learning-rate", type=float, default=0.08)
    run.add_argument("--replay-capacity", type=int, default=180)
    run.add_argument("--replay-batch-size", type=int, default=96)
    run.add_argument("--ewc-lambda", type=float, default=12.0)
    run.add_argument("--ewc-decay", type=float, default=0.9)
    run.add_argument("--drift-strength", type=float, default=0.35)
    run.add_argument("--output", type=Path, default=Path("results/run"))
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.command == "run":
        config = BenchmarkConfig(
            scenario=args.scenario,
            strategies=tuple(args.strategies),
            tasks=args.tasks,
            epochs=args.epochs,
            seed=args.seed,
            input_dim=args.input_dim,
            classes_per_task=args.classes_per_task,
            train_size=args.train_size,
            test_size=args.test_size,
            batch_size=args.batch_size,
            learning_rate=args.learning_rate,
            replay_capacity=args.replay_capacity,
            replay_batch_size=args.replay_batch_size,
            ewc_lambda=args.ewc_lambda,
            ewc_decay=args.ewc_decay,
            drift_strength=args.drift_strength,
            output=args.output,
        )
        result = run_benchmark(config)
        directory = write_report(result)
        print(f"Metis benchmark written to {directory}")
        for name, summary in result.summary.items():
            labels = ", ".join(summary["failure_labels"])
            print(
                f"{name}: accuracy={summary['average_accuracy']:.4f} "
                f"forgetting={summary['mean_forgetting']:.4f} labels={labels}"
            )


if __name__ == "__main__":
    main()

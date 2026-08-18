from dataclasses import dataclass, field
from pathlib import Path

SCENARIOS = ("class_incremental", "domain_shift", "concept_drift", "rehearsal_stress")
STRATEGIES = ("naive", "replay", "ewc", "adapter")


@dataclass(frozen=True)
class BenchmarkConfig:
    scenario: str = "class_incremental"
    strategies: tuple[str, ...] = field(default_factory=lambda: STRATEGIES)
    tasks: int = 6
    epochs: int = 20
    seed: int = 42
    input_dim: int = 12
    classes_per_task: int = 2
    train_size: int = 240
    test_size: int = 120
    batch_size: int = 64
    learning_rate: float = 0.08
    replay_capacity: int = 180
    replay_batch_size: int = 96
    ewc_lambda: float = 12.0
    ewc_decay: float = 0.9
    drift_strength: float = 0.35
    output: Path = Path("results/run")

    def __post_init__(self) -> None:
        if self.scenario not in SCENARIOS:
            raise ValueError(f"Unknown scenario: {self.scenario}")
        invalid = sorted(set(self.strategies) - set(STRATEGIES))
        if invalid:
            raise ValueError(f"Unknown strategies: {invalid}")
        if not self.strategies:
            raise ValueError("At least one strategy is required")
        if self.tasks < 2:
            raise ValueError("tasks must be at least 2")
        if self.epochs < 1:
            raise ValueError("epochs must be positive")
        if self.input_dim < 2:
            raise ValueError("input_dim must be at least 2")
        if self.classes_per_task < 2:
            raise ValueError("classes_per_task must be at least 2")
        if self.train_size < 4 or self.test_size < 4:
            raise ValueError("train_size and test_size must be at least 4")
        if self.batch_size < 1 or self.learning_rate <= 0:
            raise ValueError("batch_size and learning_rate must be positive")
        if self.replay_capacity < 1 or self.replay_batch_size < 1:
            raise ValueError("replay settings must be positive")
        if not 0 < self.ewc_decay <= 1:
            raise ValueError("ewc_decay must be in (0, 1]")
        if self.ewc_lambda < 0 or self.drift_strength < 0:
            raise ValueError("regularization values must be non-negative")

    @property
    def num_classes(self) -> int:
        return self.tasks * self.classes_per_task

    def as_dict(self) -> dict[str, object]:
        payload = dict(self.__dict__)
        payload["strategies"] = list(self.strategies)
        payload["output"] = str(self.output)
        payload["num_classes"] = self.num_classes
        return payload

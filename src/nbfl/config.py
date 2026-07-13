from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Literal


PartitionMode = Literal["random", "id", "dirichlet"]
BinningMetric = Literal[
    "variance",
    "balanced_variance",
    "balanced_variance_gm",
    "gini",
    "entropy",
]
AggregationMethod = Literal["centralized", "counting", "dirsign", "local_only"]


@dataclass(frozen=True)
class DatasetConfig:
    name: str
    path: str | Path
    target_col: str
    client_id_col: str | None = None
    drop_cols: tuple[str, ...] = ()
    positive_label: str | int | None = None


@dataclass(frozen=True)
class SplitConfig:
    test_size: float = 0.2
    validation_size: float = 0.2
    random_state: int = 42
    stratify: bool = True


@dataclass(frozen=True)
class PartitionConfig:
    n_clients: int = 8
    mode: PartitionMode = "random"
    dirichlet_alpha: float = 0.5
    min_client_size: int = 10
    random_state: int = 42


@dataclass(frozen=True)
class BinningConfig:
    metric: BinningMetric = "balanced_variance_gm"
    n_unique_threshold: int = 30
    num_rounds: int = 5
    n_width_candidates: int = 8
    range_lower: float = -1_000_000.0
    range_upper: float = 1_000_000.0
    max_bins: int = 50_000
    min_samples_per_bin_rate: float = 0.005
    min_samples_per_bin_abs: int = 5
    zoom_factor: float = 0.5


@dataclass(frozen=True)
class HashingConfig:
    n_hash_features: int = 50_000
    algorithm: Literal["sha256"] = "sha256"


@dataclass(frozen=True)
class NaiveBayesConfig:
    alpha: float = 0.01
    force_alpha: bool = True


@dataclass(frozen=True)
class DirSignConfig:
    eta: float = 0.05
    max_rounds: int = 50
    convergence_threshold: float = 1e-6
    delta: float = 1e-12


@dataclass(frozen=True)
class OutputConfig:
    root_dir: str | Path = "outputs"
    save_figures: bool = True
    save_tables: bool = True
    save_params: bool = True
    figure_dpi: int = 300


@dataclass(frozen=True)
class ExperimentConfig:
    dataset: DatasetConfig
    split: SplitConfig = field(default_factory=SplitConfig)
    partition: PartitionConfig = field(default_factory=PartitionConfig)
    binning: BinningConfig = field(default_factory=BinningConfig)
    hashing: HashingConfig = field(default_factory=HashingConfig)
    nb: NaiveBayesConfig = field(default_factory=NaiveBayesConfig)
    dirsign: DirSignConfig = field(default_factory=DirSignConfig)
    output: OutputConfig = field(default_factory=OutputConfig)
    aggregation: AggregationMethod = "dirsign"
    seed: int = 42

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def with_updates(self, **updates: Any) -> "ExperimentConfig":
        return replace(self, **updates)


def update_dataclass(instance: Any, **updates: Any) -> Any:
    return replace(instance, **updates)

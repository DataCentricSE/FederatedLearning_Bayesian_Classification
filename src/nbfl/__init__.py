from .aggregation import DirSignAggregationResult, aggregate_counting, aggregate_dirsign
from .binning import (
    BinningSpec,
    FederatedBinningResult,
    aggregate_binning_scores,
    apply_binning,
    binning_specs_to_frame,
    fit_federated_binning,
    select_continuous_features,
)
from .config import (
    BinningConfig,
    DatasetConfig,
    ExperimentConfig,
    DirSignConfig,
    HashingConfig,
    NaiveBayesConfig,
    OutputConfig,
    PartitionConfig,
    SplitConfig,
)
from .datasets import DatasetBundle, DataSplit, load_csv_dataset, make_train_validation_test_split, split_xy
from .evaluation import EvaluationResult, evaluate_classifier, evaluate_predictions
from .hashing import HashingSummary, hash_categorical_columns, hashing_summary_to_frame, sha256_hash_to_int
from .naive_bayes import CategoricalNBCounts, CategoricalNBModel, fit_categorical_nb_counts, infer_n_categories
from .partitioning import ClientPartition, PartitionSummary, partition_clients, summarize_partitions
from .preprocessing import PreprocessingResult, transform_for_categorical_nb

__all__ = [
    "BinningConfig",
    "BinningSpec",
    "CategoricalNBCounts",
    "CategoricalNBModel",
    "ClientPartition",
    "DatasetBundle",
    "DatasetConfig",
    "DataSplit",
    "EvaluationResult",
    "ExperimentConfig",
    "DirSignAggregationResult",
    "DirSignConfig",
    "FederatedBinningResult",
    "HashingConfig",
    "HashingSummary",
    "NaiveBayesConfig",
    "OutputConfig",
    "PartitionConfig",
    "PartitionSummary",
    "PreprocessingResult",
    "SplitConfig",
    "aggregate_binning_scores",
    "aggregate_counting",
    "aggregate_dirsign",
    "apply_binning",
    "binning_specs_to_frame",
    "evaluate_classifier",
    "evaluate_predictions",
    "fit_categorical_nb_counts",
    "fit_federated_binning",
    "hash_categorical_columns",
    "hashing_summary_to_frame",
    "infer_n_categories",
    "load_csv_dataset",
    "make_train_validation_test_split",
    "partition_clients",
    "select_continuous_features",
    "sha256_hash_to_int",
    "split_xy",
    "summarize_partitions",
    "transform_for_categorical_nb",
]

from .data_registry import DATASET_REGISTRY, DatasetSource, download_all, download_dataset, get_dataset_config
from .central_baselines import CentralCategoricalNBPipeline, CentralNBConfig, TreeDiscretizerConfig
from .same_preprocessing_baselines import CentralSamePreprocessingNBPipeline, SamePreprocessingNBConfig, SamePreprocessingNBArtifacts

from .fl_counting_baselines import FederatedCountingNBConfig, FederatedCountingNBPipeline
from .fl_dirsign_baselines import FederatedDirSignNBConfig, FederatedDirSignNBPipeline

from .comparison import METHOD_PROFILES, ComparisonResult, build_comparison, load_final_metrics

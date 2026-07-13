from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Iterable

import pandas as pd

from .binning import FederatedBinningResult, aggregate_binning_scores, fit_federated_binning
from .config import BinningConfig, HashingConfig, NaiveBayesConfig, PartitionConfig
from .datasets import infer_categorical_features, split_xy
from .hashing import HashingSummary
from .naive_bayes import CategoricalNBCounts, CategoricalNBModel, fit_categorical_nb_counts, infer_n_categories
from .partitioning import ClientPartition, partition_clients
from .preprocessing import PreprocessingResult, transform_for_categorical_nb


@dataclass(frozen=True)
class SamePreprocessingNBConfig:
    binning: BinningConfig = BinningConfig(max_bins=256)
    hashing: HashingConfig = HashingConfig(n_hash_features=1024)
    nb: NaiveBayesConfig = NaiveBayesConfig(alpha=0.01)
    partition: PartitionConfig = PartitionConfig(n_clients=8, mode="random", random_state=42)


@dataclass(frozen=True)
class SamePreprocessingNBArtifacts:
    model: CategoricalNBModel
    counts: CategoricalNBCounts
    binning_result: FederatedBinningResult
    train_preprocessed: PreprocessingResult
    hashing_summary: HashingSummary | None
    n_categories: list[int]
    fixed_categories: dict[str, int]
    columns_to_hash: list[str]
    partitions: list[ClientPartition]

    def params(self) -> dict:
        return {
            "binning": asdict(self.binning_result.specs[next(iter(self.binning_result.specs))]) if self.binning_result.specs else {},
            "n_categories": dict(zip(self.counts.feature_names, self.n_categories)),
            "fixed_categories": self.fixed_categories,
            "hashed_columns": self.train_preprocessed.hashed_columns,
            "binned_columns": self.train_preprocessed.binned_columns,
            "columns_to_hash": self.columns_to_hash,
        }


class CentralSamePreprocessingNBPipeline:
    def __init__(self, config: SamePreprocessingNBConfig | None = None):
        self.config = config or SamePreprocessingNBConfig()
        self.artifacts_: SamePreprocessingNBArtifacts | None = None
        self.target_col_: str | None = None
        self.feature_cols_: list[str] = []
        self.class_labels_: list[int] = []

    def fit(
        self,
        train: pd.DataFrame,
        target_col: str,
        class_labels: Iterable[int] | None = None,
        partitions: list[ClientPartition] | None = None,
        binning_result: FederatedBinningResult | None = None,
    ) -> "CentralSamePreprocessingNBPipeline":
        self.target_col_ = target_col
        self.feature_cols_ = [col for col in train.columns if col != target_col]
        self.class_labels_ = sorted(train[target_col].unique().tolist()) if class_labels is None else sorted(int(v) for v in class_labels)

        if partitions is None:
            partitions = partition_clients(train, target_col, self.config.partition)
        if binning_result is None:
            binning_result = fit_federated_binning(partitions, target_col, self.config.binning)
        binned_cols = list(binning_result.specs.keys())
        columns_to_hash = infer_categorical_features(train, target_col, exclude=binned_cols)

        train_preprocessed = transform_for_categorical_nb(
            train,
            target_col,
            binning_result.specs,
            self.config.hashing,
            columns_to_hash=columns_to_hash,
        )
        x_train, y_train = split_xy(train_preprocessed.frame, target_col)
        fixed_categories = self._fixed_category_dimensions(train_preprocessed)
        n_categories = infer_n_categories(x_train, fixed=fixed_categories)
        counts = fit_categorical_nb_counts(
            x_train,
            y_train,
            alpha=self.config.nb.alpha,
            class_labels=self.class_labels_,
            n_categories=n_categories,
        )

        self.artifacts_ = SamePreprocessingNBArtifacts(
            model=counts.to_model(),
            counts=counts,
            binning_result=binning_result,
            train_preprocessed=train_preprocessed,
            hashing_summary=train_preprocessed.hashing_summary,
            n_categories=n_categories,
            fixed_categories=fixed_categories,
            columns_to_hash=columns_to_hash,
            partitions=partitions,
        )
        return self

    def predict(self, frame: pd.DataFrame) -> pd.Series:
        artifacts = self._artifacts()
        x = self.transform_features(frame)
        return pd.Series(artifacts.model.predict(x), index=frame.index, name="prediction")

    def predict_proba(self, frame: pd.DataFrame):
        artifacts = self._artifacts()
        x = self.transform_features(frame)
        return artifacts.model.predict_proba(x)

    def transform(self, frame: pd.DataFrame) -> PreprocessingResult:
        artifacts = self._artifacts()
        if self.target_col_ is None:
            raise RuntimeError("The model has not been fitted yet.")
        return transform_for_categorical_nb(
            frame,
            self.target_col_,
            artifacts.binning_result.specs,
            self.config.hashing,
            columns_to_hash=artifacts.columns_to_hash,
        )

    def transform_features(self, frame: pd.DataFrame) -> pd.DataFrame:
        processed = self.transform(frame).frame
        if self.target_col_ in processed.columns:
            processed = processed.drop(columns=[self.target_col_])
        return processed[self._artifacts().counts.feature_names]

    def binning_specs_frame(self) -> pd.DataFrame:
        from .binning import binning_specs_to_frame

        return binning_specs_to_frame(self._artifacts().binning_result.specs)

    def binning_aggregated_scores(self) -> pd.DataFrame:
        return aggregate_binning_scores(self._artifacts().binning_result.score_table)

    def params(self) -> dict:
        artifacts = self._artifacts()
        return {
            "config": asdict(self.config),
            "feature_count": len(artifacts.counts.feature_names),
            "class_labels": [int(v) for v in artifacts.counts.class_labels.tolist()],
            "n_categories": dict(zip(artifacts.counts.feature_names, artifacts.n_categories)),
            "fixed_categories": artifacts.fixed_categories,
            "hashed_columns": artifacts.train_preprocessed.hashed_columns,
            "binned_columns": artifacts.train_preprocessed.binned_columns,
            "columns_to_hash": artifacts.columns_to_hash,
        }

    def _fixed_category_dimensions(self, preprocessing: PreprocessingResult) -> dict[str, int]:
        fixed: dict[str, int] = {}
        for col in preprocessing.hashed_columns:
            fixed[col] = int(self.config.hashing.n_hash_features)
        for col in preprocessing.binned_columns:
            fixed[col] = int(self.config.binning.max_bins)
        return fixed

    def _artifacts(self) -> SamePreprocessingNBArtifacts:
        if self.artifacts_ is None:
            raise RuntimeError("The model has not been fitted yet.")
        return self.artifacts_

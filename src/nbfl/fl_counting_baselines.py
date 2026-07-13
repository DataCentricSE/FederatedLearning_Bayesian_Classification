from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Iterable

import numpy as np
import pandas as pd

from .aggregation import aggregate_counting
from .binning import FederatedBinningResult, aggregate_binning_scores, fit_federated_binning
from .config import BinningConfig, HashingConfig, NaiveBayesConfig, PartitionConfig
from .datasets import infer_categorical_features, split_xy
from .hashing import HashingSummary
from .naive_bayes import CategoricalNBCounts, CategoricalNBModel, fit_categorical_nb_counts, infer_n_categories
from .partitioning import ClientPartition, partition_clients
from .preprocessing import PreprocessingResult, transform_for_categorical_nb


@dataclass(frozen=True)
class FederatedCountingNBConfig:
    binning: BinningConfig = BinningConfig(max_bins=256)
    hashing: HashingConfig = HashingConfig(n_hash_features=1024)
    nb: NaiveBayesConfig = NaiveBayesConfig(alpha=0.01)
    partition: PartitionConfig = PartitionConfig(n_clients=8, mode="random", random_state=42)


@dataclass(frozen=True)
class LocalNBArtifacts:
    client_id: int
    n_samples: int
    class_count: np.ndarray
    counts: CategoricalNBCounts


@dataclass(frozen=True)
class FederatedCountingNBArtifacts:
    model: CategoricalNBModel
    global_counts: CategoricalNBCounts
    local_artifacts: list[LocalNBArtifacts]
    binning_result: FederatedBinningResult
    hashing_summary: HashingSummary | None
    n_categories: list[int]
    fixed_categories: dict[str, int]
    columns_to_hash: list[str]
    partitions: list[ClientPartition]
    train_preprocessed: PreprocessingResult

    def local_class_counts_frame(self) -> pd.DataFrame:
        rows: list[dict[str, int | float]] = []
        labels = self.global_counts.class_labels.tolist()
        for local in self.local_artifacts:
            row: dict[str, int | float] = {"client_id": int(local.client_id), "n_samples": int(local.n_samples)}
            for label, count in zip(labels, local.class_count):
                row[f"class_{int(label)}_count"] = float(count)
            rows.append(row)
        return pd.DataFrame(rows)

    def local_model_sizes_frame(self) -> pd.DataFrame:
        rows = []
        for local in self.local_artifacts:
            category_cells = int(sum(counts.size for counts in local.counts.category_count))
            rows.append(
                {
                    "client_id": int(local.client_id),
                    "n_samples": int(local.n_samples),
                    "n_classes": int(len(local.counts.class_labels)),
                    "n_features": int(len(local.counts.feature_names)),
                    "category_count_cells": category_cells,
                }
            )
        return pd.DataFrame(rows)


class FederatedCountingNBPipeline:
    """Federated utility baseline using sufficient-statistic count aggregation.

    This pipeline uses the same score-based binning and SHA-256 hashing layer as
    the final FLNB model. Local clients then fit CategoricalNB sufficient
    statistics, and the server aggregates the count tables. It is intended as a
    utility upper-bound, not as the privacy-conscious proposed method.
    """

    def __init__(self, config: FederatedCountingNBConfig | None = None):
        self.config = config or FederatedCountingNBConfig()
        self.artifacts_: FederatedCountingNBArtifacts | None = None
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
    ) -> "FederatedCountingNBPipeline":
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
        x_train, _ = split_xy(train_preprocessed.frame, target_col)
        fixed_categories = self._fixed_category_dimensions(train_preprocessed)
        n_categories = infer_n_categories(x_train, fixed=fixed_categories)

        local_artifacts: list[LocalNBArtifacts] = []
        local_counts: list[CategoricalNBCounts] = []
        for part in partitions:
            part_preprocessed = transform_for_categorical_nb(
                part.data,
                target_col,
                binning_result.specs,
                self.config.hashing,
                columns_to_hash=columns_to_hash,
            )
            x_local, y_local = split_xy(part_preprocessed.frame, target_col)
            counts = fit_categorical_nb_counts(
                x_local,
                y_local,
                alpha=self.config.nb.alpha,
                class_labels=self.class_labels_,
                n_categories=n_categories,
            )
            local_counts.append(counts)
            local_artifacts.append(
                LocalNBArtifacts(
                    client_id=int(part.client_id),
                    n_samples=int(len(part.data)),
                    class_count=counts.class_count.copy(),
                    counts=counts,
                )
            )

        global_counts = _aggregate_counts_only(local_counts, alpha=self.config.nb.alpha)
        model = aggregate_counting(local_counts)

        self.artifacts_ = FederatedCountingNBArtifacts(
            model=model,
            global_counts=global_counts,
            local_artifacts=local_artifacts,
            binning_result=binning_result,
            hashing_summary=train_preprocessed.hashing_summary,
            n_categories=n_categories,
            fixed_categories=fixed_categories,
            columns_to_hash=columns_to_hash,
            partitions=partitions,
            train_preprocessed=train_preprocessed,
        )
        return self

    def predict(self, frame: pd.DataFrame) -> pd.Series:
        artifacts = self._artifacts()
        x = self.transform_features(frame)
        return pd.Series(artifacts.model.predict(x), index=frame.index, name="prediction")

    def predict_proba(self, frame: pd.DataFrame) -> np.ndarray:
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
        return processed[self._artifacts().global_counts.feature_names]

    def binning_aggregated_scores(self) -> pd.DataFrame:
        return aggregate_binning_scores(self._artifacts().binning_result.score_table)

    def params(self) -> dict:
        artifacts = self._artifacts()
        return {
            "config": asdict(self.config),
            "aggregation": "counting",
            "role": "federated_utility_upper_bound",
            "feature_count": len(artifacts.global_counts.feature_names),
            "class_labels": [int(v) for v in artifacts.global_counts.class_labels.tolist()],
            "n_categories": dict(zip(artifacts.global_counts.feature_names, artifacts.n_categories)),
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

    def _artifacts(self) -> FederatedCountingNBArtifacts:
        if self.artifacts_ is None:
            raise RuntimeError("The model has not been fitted yet.")
        return self.artifacts_


def _aggregate_counts_only(local_counts: list[CategoricalNBCounts], alpha: float) -> CategoricalNBCounts:
    from .naive_bayes import aggregate_counts

    return aggregate_counts(local_counts, alpha=alpha)

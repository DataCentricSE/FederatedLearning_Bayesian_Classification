from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Iterable

import numpy as np
import pandas as pd

from .aggregation import DirSignAggregationResult, aggregate_dirsign
from .binning import FederatedBinningResult, aggregate_binning_scores, fit_federated_binning
from .config import BinningConfig, DirSignConfig, HashingConfig, NaiveBayesConfig, PartitionConfig
from .datasets import infer_categorical_features, split_xy
from .hashing import HashingSummary
from .naive_bayes import CategoricalNBCounts, CategoricalNBModel, fit_categorical_nb_counts, infer_n_categories
from .partitioning import ClientPartition, partition_clients
from .preprocessing import PreprocessingResult, transform_for_categorical_nb


@dataclass(frozen=True)
class FederatedDirSignNBConfig:
    binning: BinningConfig = BinningConfig(max_bins=256)
    hashing: HashingConfig = HashingConfig(n_hash_features=1024)
    nb: NaiveBayesConfig = NaiveBayesConfig(alpha=0.01)
    partition: PartitionConfig = PartitionConfig(n_clients=8, mode="random", random_state=42)
    dirsign: DirSignConfig = DirSignConfig(eta=0.05, max_rounds=50, convergence_threshold=1e-6, delta=1e-12)


@dataclass(frozen=True)
class DirSignLocalArtifacts:
    client_id: int
    n_samples: int
    class_count: np.ndarray
    counts: CategoricalNBCounts


@dataclass(frozen=True)
class FederatedDirSignNBArtifacts:
    model: CategoricalNBModel
    dirsign_result: DirSignAggregationResult
    local_artifacts: list[DirSignLocalArtifacts]
    binning_result: FederatedBinningResult
    hashing_summary: HashingSummary | None
    n_categories: list[int]
    fixed_categories: dict[str, int]
    columns_to_hash: list[str]
    partitions: list[ClientPartition]
    train_preprocessed: PreprocessingResult

    def local_class_counts_frame(self) -> pd.DataFrame:
        rows: list[dict[str, int | float]] = []
        labels = self.model.class_labels.tolist()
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

    def communication_profile_frame(self) -> pd.DataFrame:
        n_classes = int(len(self.model.class_labels))
        n_features = int(len(self.model.feature_names))
        pmf_cells = int(sum(n_classes * int(n_cat) for n_cat in self.n_categories))
        support_cells = n_classes
        rows = [
            {
                "quantity": "classes",
                "value": n_classes,
                "note": "Number of class-support values used for support-weighted aggregation.",
            },
            {
                "quantity": "features",
                "value": n_features,
                "note": "Number of CategoricalNB input features after preprocessing.",
            },
            {
                "quantity": "pmf_cells",
                "value": pmf_cells,
                "note": "Class-conditional PMF cells across all features.",
            },
            {
                "quantity": "max_direction_cells_per_client_round",
                "value": pmf_cells,
                "note": "Maximum number of normalized PMF correction-direction values before omitting locally absent class rows.",
            },
            {
                "quantity": "class_support_cells_per_client_round",
                "value": support_cells,
                "note": "Class supports transmitted for support-weighted direction aggregation.",
            },
            {
                "quantity": "rounds_recorded",
                "value": int(len(self.dirsign_result.history)),
                "note": "Actual DirSign aggregation rounds until convergence or max_rounds.",
            },
        ]
        return pd.DataFrame(rows)


class FederatedDirSignNBPipeline:
    """Federated CategoricalNB pipeline with DirSign PMF aggregation.

    The preprocessing layer follows the manuscript: federated binning is used for
    continuous variables and deterministic SHA-256 hashing provides cross-client
    categorical consistency. Local clients fit CategoricalNB sufficient statistics
    locally. The proposed aggregation branch then transmits normalized PMF
    correction directions and class supports instead of full local feature-class
    count tables.
    """

    def __init__(self, config: FederatedDirSignNBConfig | None = None):
        self.config = config or FederatedDirSignNBConfig()
        self.artifacts_: FederatedDirSignNBArtifacts | None = None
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
    ) -> "FederatedDirSignNBPipeline":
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

        local_artifacts: list[DirSignLocalArtifacts] = []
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
                DirSignLocalArtifacts(
                    client_id=int(part.client_id),
                    n_samples=int(len(part.data)),
                    class_count=counts.class_count.copy(),
                    counts=counts,
                )
            )

        dirsign_result = aggregate_dirsign(local_counts, self.config.dirsign)

        self.artifacts_ = FederatedDirSignNBArtifacts(
            model=dirsign_result.model,
            dirsign_result=dirsign_result,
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
        return processed[self._artifacts().model.feature_names]

    def binning_aggregated_scores(self) -> pd.DataFrame:
        return aggregate_binning_scores(self._artifacts().binning_result.score_table)

    def params(self) -> dict:
        artifacts = self._artifacts()
        return {
            "config": asdict(self.config),
            "aggregation": "dirsign",
            "role": "proposed_direction_based_pmf_aggregation",
            "feature_count": len(artifacts.model.feature_names),
            "class_labels": [int(v) for v in artifacts.model.class_labels.tolist()],
            "n_categories": dict(zip(artifacts.model.feature_names, artifacts.n_categories)),
            "fixed_categories": artifacts.fixed_categories,
            "hashed_columns": artifacts.train_preprocessed.hashed_columns,
            "binned_columns": artifacts.train_preprocessed.binned_columns,
            "columns_to_hash": artifacts.columns_to_hash,
            "dirsign_rounds": int(len(artifacts.dirsign_result.history)),
        }

    def _fixed_category_dimensions(self, preprocessing: PreprocessingResult) -> dict[str, int]:
        fixed: dict[str, int] = {}
        for col in preprocessing.hashed_columns:
            fixed[col] = int(self.config.hashing.n_hash_features)
        for col in preprocessing.binned_columns:
            fixed[col] = int(self.config.binning.max_bins)
        return fixed

    def _artifacts(self) -> FederatedDirSignNBArtifacts:
        if self.artifacts_ is None:
            raise RuntimeError("The model has not been fitted yet.")
        return self.artifacts_

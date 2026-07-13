from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Iterable

import numpy as np
import pandas as pd

from .binning import FederatedBinningResult, aggregate_binning_scores, fit_federated_binning
from .config import BinningConfig, HashingConfig, NaiveBayesConfig, PartitionConfig
from .datasets import infer_categorical_features, split_xy
from .evaluation import evaluate_predictions
from .hashing import HashingSummary
from .naive_bayes import CategoricalNBCounts, CategoricalNBModel, fit_categorical_nb_counts, infer_n_categories
from .partitioning import ClientPartition, partition_clients
from .preprocessing import PreprocessingResult, transform_for_categorical_nb


CORE_METRICS = [
    "accuracy",
    "balanced_accuracy",
    "macro_precision",
    "macro_recall",
    "macro_f1",
    "weighted_precision",
    "weighted_recall",
    "weighted_f1",
    "mcc",
]


@dataclass(frozen=True)
class LocalOnlyNBConfig:
    """Configuration for the no-aggregation local-only baseline.

    The baseline deliberately uses the same FL-compatible preprocessing layer as
    the federated methods. The only removed component is model aggregation: every
    client keeps and evaluates its own CategoricalNB model.
    """

    binning: BinningConfig = BinningConfig(max_bins=256)
    hashing: HashingConfig = HashingConfig(n_hash_features=1024)
    nb: NaiveBayesConfig = NaiveBayesConfig(alpha=0.01)
    partition: PartitionConfig = PartitionConfig(n_clients=8, mode="random", random_state=42)


@dataclass(frozen=True)
class LocalOnlyClientModel:
    client_id: int
    n_samples: int
    class_count: np.ndarray
    counts: CategoricalNBCounts
    model: CategoricalNBModel


@dataclass(frozen=True)
class LocalOnlyEvaluation:
    client_metrics: pd.DataFrame
    summary_metrics: pd.DataFrame
    classification_report_summary: pd.DataFrame
    confusion_matrix_mean: pd.DataFrame
    confusion_matrix_sum: pd.DataFrame
    prediction_matrix: pd.DataFrame


@dataclass(frozen=True)
class LocalOnlyNBArtifacts:
    client_models: list[LocalOnlyClientModel]
    binning_result: FederatedBinningResult
    train_preprocessed: PreprocessingResult
    hashing_summary: HashingSummary | None
    n_categories: list[int]
    fixed_categories: dict[str, int]
    columns_to_hash: list[str]
    partitions: list[ClientPartition]
    feature_names: list[str]
    class_labels: np.ndarray

    def local_class_counts_frame(self) -> pd.DataFrame:
        rows: list[dict[str, int | float]] = []
        labels = self.class_labels.tolist()
        for local in self.client_models:
            row: dict[str, int | float] = {"client_id": int(local.client_id), "n_samples": int(local.n_samples)}
            for label, count in zip(labels, local.class_count):
                row[f"class_{int(label)}_count"] = float(count)
            rows.append(row)
        return pd.DataFrame(rows)

    def local_model_sizes_frame(self) -> pd.DataFrame:
        rows = []
        for local in self.client_models:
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


class LocalOnlyNBPipeline:
    """No-aggregation local-only CategoricalNB baseline.

    This baseline answers a different question from the centralized reference:
    it estimates how well isolated clients perform if no federated model
    aggregation is performed. For comparability, it uses the same score-based
    binning and SHA-256 hashing preprocessing as the FL methods.
    """

    def __init__(self, config: LocalOnlyNBConfig | None = None):
        self.config = config or LocalOnlyNBConfig()
        self.artifacts_: LocalOnlyNBArtifacts | None = None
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
    ) -> "LocalOnlyNBPipeline":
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

        client_models: list[LocalOnlyClientModel] = []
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
            client_models.append(
                LocalOnlyClientModel(
                    client_id=int(part.client_id),
                    n_samples=int(len(part.data)),
                    class_count=counts.class_count.copy(),
                    counts=counts,
                    model=counts.to_model(),
                )
            )

        self.artifacts_ = LocalOnlyNBArtifacts(
            client_models=client_models,
            binning_result=binning_result,
            train_preprocessed=train_preprocessed,
            hashing_summary=train_preprocessed.hashing_summary,
            n_categories=n_categories,
            fixed_categories=fixed_categories,
            columns_to_hash=columns_to_hash,
            partitions=partitions,
            feature_names=list(x_train.columns),
            class_labels=np.asarray(self.class_labels_, dtype=int),
        )
        return self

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
        return processed[self._artifacts().feature_names]

    def predict_client(self, frame: pd.DataFrame, client_id: int) -> pd.Series:
        x = self.transform_features(frame)
        local = self._client_model(client_id)
        return pd.Series(local.model.predict(x), index=frame.index, name=f"client_{client_id}_prediction")

    def predict_all_clients(self, frame: pd.DataFrame) -> pd.DataFrame:
        x = self.transform_features(frame)
        data = {}
        for local in self._artifacts().client_models:
            data[f"client_{local.client_id}"] = local.model.predict(x)
        return pd.DataFrame(data, index=frame.index)

    def evaluate_all_clients(self, frame: pd.DataFrame, target_col: str, class_names: list[str] | None = None) -> LocalOnlyEvaluation:
        artifacts = self._artifacts()
        x = self.transform_features(frame)
        y_true = frame[target_col]
        metric_rows: list[dict] = []
        report_rows: list[pd.DataFrame] = []
        confusion_matrices: list[pd.DataFrame] = []
        predictions: dict[str, np.ndarray] = {}

        for local in artifacts.client_models:
            y_pred = local.model.predict(x)
            predictions[f"client_{local.client_id}"] = y_pred
            result = evaluate_predictions(y_true, y_pred, class_names=class_names)

            metrics = result.metrics.iloc[0].to_dict()
            metric_rows.append(
                {
                    "client_id": int(local.client_id),
                    "client_train_samples": int(local.n_samples),
                    **metrics,
                }
            )
            report = result.classification_report.copy()
            report.insert(0, "client_id", int(local.client_id))
            report.insert(1, "client_train_samples", int(local.n_samples))
            report_rows.append(report)
            confusion_matrices.append(result.confusion_matrix.astype(float))

        client_metrics = pd.DataFrame(metric_rows)
        report_all = pd.concat(report_rows, ignore_index=True) if report_rows else pd.DataFrame()
        prediction_matrix = pd.DataFrame(predictions, index=frame.index)

        summary = summarize_local_metric_frame(client_metrics)
        report_summary = summarize_local_classification_reports(report_all)
        cm_mean, cm_sum = summarize_confusion_matrices(confusion_matrices)

        return LocalOnlyEvaluation(
            client_metrics=client_metrics,
            summary_metrics=summary,
            classification_report_summary=report_summary,
            confusion_matrix_mean=cm_mean,
            confusion_matrix_sum=cm_sum,
            prediction_matrix=prediction_matrix,
        )

    def binning_aggregated_scores(self) -> pd.DataFrame:
        return aggregate_binning_scores(self._artifacts().binning_result.score_table)

    def params(self) -> dict:
        artifacts = self._artifacts()
        return {
            "config": asdict(self.config),
            "feature_count": len(artifacts.feature_names),
            "class_labels": [int(v) for v in artifacts.class_labels.tolist()],
            "n_categories": dict(zip(artifacts.feature_names, artifacts.n_categories)),
            "fixed_categories": artifacts.fixed_categories,
            "hashed_columns": artifacts.train_preprocessed.hashed_columns,
            "binned_columns": artifacts.train_preprocessed.binned_columns,
            "columns_to_hash": artifacts.columns_to_hash,
            "n_local_models": len(artifacts.client_models),
            "baseline_note": "Local-only baseline: each client keeps its own model; no server-side model aggregation is performed.",
        }

    def _fixed_category_dimensions(self, preprocessing: PreprocessingResult) -> dict[str, int]:
        fixed: dict[str, int] = {}
        for col in preprocessing.hashed_columns:
            fixed[col] = int(self.config.hashing.n_hash_features)
        for col in preprocessing.binned_columns:
            fixed[col] = int(self.config.binning.max_bins)
        return fixed

    def _client_model(self, client_id: int) -> LocalOnlyClientModel:
        for local in self._artifacts().client_models:
            if local.client_id == client_id:
                return local
        raise KeyError(f"Unknown client_id: {client_id}")

    def _artifacts(self) -> LocalOnlyNBArtifacts:
        if self.artifacts_ is None:
            raise RuntimeError("The model has not been fitted yet.")
        return self.artifacts_


def summarize_local_metric_frame(client_metrics: pd.DataFrame, metric_cols: Iterable[str] = CORE_METRICS) -> pd.DataFrame:
    if client_metrics.empty:
        return pd.DataFrame()

    rows: dict[str, object] = {
        "n_clients_evaluated": int(len(client_metrics)),
        "total_client_train_samples": int(client_metrics["client_train_samples"].sum()) if "client_train_samples" in client_metrics else 0,
        "summary_rule_for_core_metrics": "client_mean_on_global_test",
    }
    weights = None
    if "client_train_samples" in client_metrics and client_metrics["client_train_samples"].sum() > 0:
        weights = client_metrics["client_train_samples"].to_numpy(dtype=float)
        weights = weights / weights.sum()

    for metric in metric_cols:
        if metric not in client_metrics.columns:
            continue
        values = pd.to_numeric(client_metrics[metric], errors="coerce").to_numpy(dtype=float)
        valid = np.isfinite(values)
        if not valid.any():
            continue
        rows[metric] = float(np.nanmean(values))
        rows[f"{metric}_mean"] = float(np.nanmean(values))
        rows[f"{metric}_std"] = float(np.nanstd(values, ddof=0))
        rows[f"{metric}_min"] = float(np.nanmin(values))
        rows[f"{metric}_max"] = float(np.nanmax(values))
        if weights is not None:
            rows[f"{metric}_weighted_mean"] = float(np.sum(values[valid] * weights[valid]) / np.sum(weights[valid]))

    return pd.DataFrame([rows])


def summarize_local_classification_reports(report_all: pd.DataFrame) -> pd.DataFrame:
    if report_all.empty:
        return pd.DataFrame()
    metric_cols = [col for col in ["precision", "recall", "f1-score", "support"] if col in report_all.columns]
    rows = []
    for label, group in report_all.groupby("label", sort=False):
        row = {"label": label, "n_clients": int(group["client_id"].nunique()) if "client_id" in group else len(group)}
        for col in metric_cols:
            values = pd.to_numeric(group[col], errors="coerce")
            row[f"{col}_mean"] = float(values.mean())
            row[f"{col}_std"] = float(values.std(ddof=0)) if len(values) else float("nan")
            row[f"{col}_min"] = float(values.min())
            row[f"{col}_max"] = float(values.max())
        rows.append(row)
    return pd.DataFrame(rows)


def summarize_confusion_matrices(confusion_matrices: list[pd.DataFrame]) -> tuple[pd.DataFrame, pd.DataFrame]:
    if not confusion_matrices:
        return pd.DataFrame(), pd.DataFrame()
    labels_index = confusion_matrices[0].index
    labels_columns = confusion_matrices[0].columns
    stacked = np.stack([cm.reindex(index=labels_index, columns=labels_columns, fill_value=0).to_numpy(dtype=float) for cm in confusion_matrices])
    cm_mean = pd.DataFrame(stacked.mean(axis=0), index=labels_index, columns=labels_columns)
    cm_sum = pd.DataFrame(stacked.sum(axis=0), index=labels_index, columns=labels_columns)
    return cm_mean, cm_sum

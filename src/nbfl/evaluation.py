from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
)


@dataclass(frozen=True)
class EvaluationResult:
    metrics: pd.DataFrame
    classification_report: pd.DataFrame
    confusion_matrix: pd.DataFrame
    y_true: np.ndarray
    y_pred: np.ndarray


def evaluate_predictions(
    y_true: np.ndarray | pd.Series,
    y_pred: np.ndarray | pd.Series,
    class_names: list[str] | None = None,
    average_zero_division: int = 0,
) -> EvaluationResult:
    y_true_arr = np.asarray(y_true)
    y_pred_arr = np.asarray(y_pred)
    labels = np.sort(np.unique(np.concatenate([y_true_arr, y_pred_arr])))
    display_labels = _display_labels(labels, class_names)

    metrics = {
        "accuracy": accuracy_score(y_true_arr, y_pred_arr),
        "balanced_accuracy": balanced_accuracy_score(y_true_arr, y_pred_arr),
        "macro_precision": precision_score(y_true_arr, y_pred_arr, average="macro", zero_division=average_zero_division),
        "macro_recall": recall_score(y_true_arr, y_pred_arr, average="macro", zero_division=average_zero_division),
        "macro_f1": f1_score(y_true_arr, y_pred_arr, average="macro", zero_division=average_zero_division),
        "weighted_precision": precision_score(y_true_arr, y_pred_arr, average="weighted", zero_division=average_zero_division),
        "weighted_recall": recall_score(y_true_arr, y_pred_arr, average="weighted", zero_division=average_zero_division),
        "weighted_f1": f1_score(y_true_arr, y_pred_arr, average="weighted", zero_division=average_zero_division),
        "mcc": matthews_corrcoef(y_true_arr, y_pred_arr),
    }

    report = classification_report(
        y_true_arr,
        y_pred_arr,
        labels=labels,
        target_names=display_labels,
        zero_division=average_zero_division,
        output_dict=True,
    )
    report_df = pd.DataFrame(report).T.reset_index(names="label")

    cm = confusion_matrix(y_true_arr, y_pred_arr, labels=labels)
    cm_df = pd.DataFrame(cm, index=display_labels, columns=display_labels)

    return EvaluationResult(
        metrics=pd.DataFrame([metrics]),
        classification_report=report_df,
        confusion_matrix=cm_df,
        y_true=y_true_arr,
        y_pred=y_pred_arr,
    )


def evaluate_classifier(model: Any, x_test: pd.DataFrame, y_test: pd.Series, class_names: list[str] | None = None) -> EvaluationResult:
    y_pred = model.predict(x_test)
    return evaluate_predictions(y_test, y_pred, class_names=class_names)


def add_run_metadata(metrics: pd.DataFrame, metadata: dict[str, Any]) -> pd.DataFrame:
    out = metrics.copy()
    for key, value in metadata.items():
        out.insert(0, key, value)
    return out


def summarize_many(results: list[pd.DataFrame], group_cols: list[str]) -> pd.DataFrame:
    if not results:
        return pd.DataFrame()
    data = pd.concat(results, ignore_index=True)
    metric_cols = [c for c in data.columns if c not in group_cols and pd.api.types.is_numeric_dtype(data[c])]
    summary = data.groupby(group_cols)[metric_cols].agg(["mean", "std", "min", "max"])
    summary.columns = ["_".join(col).strip() for col in summary.columns.values]
    return summary.reset_index()


def _display_labels(labels: np.ndarray, class_names: list[str] | None) -> list[str]:
    if class_names is None:
        return [str(label) for label in labels]
    out = []
    for label in labels:
        idx = int(label)
        out.append(class_names[idx] if 0 <= idx < len(class_names) else str(label))
    return out

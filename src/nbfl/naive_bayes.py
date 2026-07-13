from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd


EPS = 1e-300


@dataclass(frozen=True)
class CategoricalNBModel:
    class_prior: np.ndarray
    feature_prob: list[np.ndarray]
    feature_names: list[str]
    class_labels: np.ndarray

    def predict_log_proba(self, x: pd.DataFrame | np.ndarray) -> np.ndarray:
        x_arr = _as_2d_int_array(x)
        if x_arr.shape[1] != len(self.feature_prob):
            raise ValueError(f"Expected {len(self.feature_prob)} features, got {x_arr.shape[1]}.")

        log_prob = np.log(np.clip(self.class_prior, EPS, 1.0))[None, :].repeat(x_arr.shape[0], axis=0)
        for j, probs in enumerate(self.feature_prob):
            values = x_arr[:, j]
            n_classes, n_categories = probs.shape
            feature_log = np.empty((x_arr.shape[0], n_classes), dtype=float)
            fallback = np.log(np.clip(np.full(n_classes, EPS), EPS, 1.0))
            for i, value in enumerate(values):
                if 0 <= value < n_categories:
                    feature_log[i, :] = np.log(np.clip(probs[:, value], EPS, 1.0))
                else:
                    feature_log[i, :] = fallback
            log_prob += feature_log
        return log_prob

    def predict_proba(self, x: pd.DataFrame | np.ndarray) -> np.ndarray:
        log_prob = self.predict_log_proba(x)
        log_prob -= log_prob.max(axis=1, keepdims=True)
        prob = np.exp(log_prob)
        return prob / prob.sum(axis=1, keepdims=True)

    def predict(self, x: pd.DataFrame | np.ndarray) -> np.ndarray:
        return self.class_labels[np.argmax(self.predict_log_proba(x), axis=1)]


@dataclass(frozen=True)
class CategoricalNBCounts:
    class_count: np.ndarray
    category_count: list[np.ndarray]
    feature_names: list[str]
    class_labels: np.ndarray
    n_categories: list[int]
    alpha: float = 0.01

    def class_prior(self) -> np.ndarray:
        counts = self.class_count.astype(float)
        prior = counts + self.alpha
        return prior / prior.sum()

    def feature_probabilities(self) -> list[np.ndarray]:
        probabilities = []
        for counts, n_cat in zip(self.category_count, self.n_categories):
            denom = self.class_count[:, None] + self.alpha * n_cat
            probs = (counts.astype(float) + self.alpha) / np.maximum(denom, EPS)
            probs = probs / probs.sum(axis=1, keepdims=True)
            probabilities.append(probs)
        return probabilities

    def to_model(self) -> CategoricalNBModel:
        return CategoricalNBModel(
            class_prior=self.class_prior(),
            feature_prob=self.feature_probabilities(),
            feature_names=self.feature_names,
            class_labels=self.class_labels,
        )


def fit_categorical_nb_counts(
    x: pd.DataFrame,
    y: pd.Series | np.ndarray,
    alpha: float = 0.01,
    class_labels: Iterable[int] | None = None,
    n_categories: Iterable[int] | None = None,
) -> CategoricalNBCounts:
    x_int = ensure_nonnegative_integer_frame(x)
    y_arr = np.asarray(y, dtype=int)
    labels = np.asarray(sorted(np.unique(y_arr)) if class_labels is None else list(class_labels), dtype=int)
    label_to_pos = {label: i for i, label in enumerate(labels)}
    y_pos = np.asarray([label_to_pos[label] for label in y_arr], dtype=int)

    if n_categories is None:
        n_categories_list = [int(x_int[col].max()) + 1 if len(x_int) else 1 for col in x_int.columns]
    else:
        n_categories_list = [int(v) for v in n_categories]

    class_count = np.bincount(y_pos, minlength=len(labels)).astype(float)
    category_count: list[np.ndarray] = []
    for col, n_cat in zip(x_int.columns, n_categories_list):
        if n_cat <= 0:
            raise ValueError("n_categories values must be positive.")
        counts = np.zeros((len(labels), n_cat), dtype=float)
        values = x_int[col].to_numpy(dtype=int)
        valid = (values >= 0) & (values < n_cat)
        np.add.at(counts, (y_pos[valid], values[valid]), 1.0)
        category_count.append(counts)

    return CategoricalNBCounts(
        class_count=class_count,
        category_count=category_count,
        feature_names=list(x_int.columns),
        class_labels=labels,
        n_categories=n_categories_list,
        alpha=alpha,
    )


def aggregate_counts(models: list[CategoricalNBCounts], alpha: float | None = None) -> CategoricalNBCounts:
    if not models:
        raise ValueError("At least one local model is required for count aggregation.")
    reference = models[0]
    class_count = np.zeros_like(reference.class_count, dtype=float)
    category_count = [np.zeros_like(counts, dtype=float) for counts in reference.category_count]

    for model in models:
        _validate_compatible(reference, model)
        class_count += model.class_count
        for j, counts in enumerate(model.category_count):
            category_count[j] += counts

    return CategoricalNBCounts(
        class_count=class_count,
        category_count=category_count,
        feature_names=reference.feature_names,
        class_labels=reference.class_labels,
        n_categories=reference.n_categories,
        alpha=reference.alpha if alpha is None else alpha,
    )


def ensure_nonnegative_integer_frame(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    for col in out.columns:
        values = pd.to_numeric(out[col], errors="coerce").fillna(0)
        values = np.floor(values).astype("int64")
        if (values < 0).any():
            raise ValueError(f"CategoricalNB input feature contains negative values: {col}")
        out[col] = values
    return out


def infer_n_categories(x: pd.DataFrame, minimum: int = 1, fixed: dict[str, int] | None = None) -> list[int]:
    fixed = fixed or {}
    n_categories = []
    for col in x.columns:
        if col in fixed:
            n_categories.append(int(fixed[col]))
        else:
            max_value = int(pd.to_numeric(x[col], errors="coerce").fillna(0).max()) if len(x) else 0
            n_categories.append(max(max_value + 1, minimum))
    return n_categories


def _validate_compatible(reference: CategoricalNBCounts, model: CategoricalNBCounts) -> None:
    if reference.feature_names != model.feature_names:
        raise ValueError("Local models have different feature order or feature names.")
    if not np.array_equal(reference.class_labels, model.class_labels):
        raise ValueError("Local models have different class labels.")
    if reference.n_categories != model.n_categories:
        raise ValueError("Local models have different category dimensions.")


def _as_2d_int_array(x: pd.DataFrame | np.ndarray) -> np.ndarray:
    if isinstance(x, pd.DataFrame):
        return ensure_nonnegative_integer_frame(x).to_numpy(dtype=int)
    arr = np.asarray(x)
    if arr.ndim != 2:
        raise ValueError("Input must be a 2D array or DataFrame.")
    arr = np.floor(np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)).astype(int)
    if (arr < 0).any():
        raise ValueError("CategoricalNB input contains negative values.")
    return arr

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.naive_bayes import CategoricalNB
from sklearn.preprocessing import OrdinalEncoder
from sklearn.tree import DecisionTreeClassifier

from .datasets import infer_numeric_features, split_xy


@dataclass(frozen=True)
class TreeDiscretizerConfig:
    max_leaf_nodes: int = 16
    min_samples_leaf_ratio: float = 0.005
    min_samples_leaf_abs: int = 5
    criterion: str = "gini"
    random_state: int = 42


@dataclass(frozen=True)
class CentralNBConfig:
    alpha: float = 0.01
    force_alpha: bool = True
    discretizer: TreeDiscretizerConfig = TreeDiscretizerConfig()


@dataclass(frozen=True)
class FeatureDiscretizationInfo:
    feature: str
    n_thresholds: int
    thresholds: tuple[float, ...]
    min_samples_leaf: int


class SupervisedTreeDiscretizer:
    """Univariate supervised discretizer for publication-safe central NB baselines.

    It is a lightweight replacement for feature-engine's DecisionTreeDiscretiser in
    environments where feature-engine is unavailable. Each numeric variable is fitted
    with a shallow single-feature decision tree, and the learned split thresholds are
    used as bin boundaries.
    """

    def __init__(self, config: TreeDiscretizerConfig | None = None):
        self.config = config or TreeDiscretizerConfig()
        self.numeric_features_: list[str] = []
        self.thresholds_: dict[str, np.ndarray] = {}
        self.info_: list[FeatureDiscretizationInfo] = []

    def fit(self, x: pd.DataFrame, y: pd.Series, numeric_features: Iterable[str] | None = None) -> "SupervisedTreeDiscretizer":
        self.numeric_features_ = list(numeric_features) if numeric_features is not None else infer_numeric_features(pd.concat([x, y.rename("__target__")], axis=1), "__target__")
        n_samples = len(x)
        min_samples_leaf = max(self.config.min_samples_leaf_abs, int(np.ceil(self.config.min_samples_leaf_ratio * n_samples)))
        self.thresholds_.clear()
        self.info_.clear()

        for feature in self.numeric_features_:
            values = pd.to_numeric(x[feature], errors="coerce")
            mask = values.notna() & y.notna()
            unique_values = np.unique(values[mask].to_numpy(dtype=float))
            if mask.sum() < 2 or len(unique_values) <= 2:
                thresholds = np.array([], dtype=float)
            else:
                tree = DecisionTreeClassifier(
                    criterion=self.config.criterion,
                    max_leaf_nodes=self.config.max_leaf_nodes,
                    min_samples_leaf=min_samples_leaf,
                    random_state=self.config.random_state,
                )
                tree.fit(values[mask].to_numpy(dtype=float).reshape(-1, 1), y[mask].to_numpy())
                thresholds = tree.tree_.threshold
                thresholds = np.sort(thresholds[thresholds != -2.0]).astype(float)
                thresholds = np.unique(thresholds)

            self.thresholds_[feature] = thresholds
            self.info_.append(
                FeatureDiscretizationInfo(
                    feature=feature,
                    n_thresholds=int(len(thresholds)),
                    thresholds=tuple(float(t) for t in thresholds),
                    min_samples_leaf=int(min_samples_leaf),
                )
            )
        return self

    def transform(self, x: pd.DataFrame) -> pd.DataFrame:
        out = x.copy()
        for feature, thresholds in self.thresholds_.items():
            if feature not in out.columns:
                continue
            values = pd.to_numeric(out[feature], errors="coerce")
            fill_value = values.median() if values.notna().any() else 0.0
            values = values.fillna(fill_value).to_numpy(dtype=float)
            out[feature] = np.digitize(values, thresholds, right=False).astype(int)
        return out

    def fit_transform(self, x: pd.DataFrame, y: pd.Series, numeric_features: Iterable[str] | None = None) -> pd.DataFrame:
        return self.fit(x, y, numeric_features=numeric_features).transform(x)

    def info_frame(self) -> pd.DataFrame:
        return pd.DataFrame([asdict(info) for info in self.info_])


class CentralCategoricalNBPipeline:
    def __init__(self, config: CentralNBConfig | None = None):
        self.config = config or CentralNBConfig()
        self.discretizer = SupervisedTreeDiscretizer(self.config.discretizer)
        self.encoder = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1, encoded_missing_value=-1)
        self.model = CategoricalNB(alpha=self.config.alpha, force_alpha=self.config.force_alpha)
        self.feature_cols_: list[str] = []

    def fit(self, train: pd.DataFrame, target_col: str) -> "CentralCategoricalNBPipeline":
        x_train, y_train = split_xy(train, target_col)
        self.feature_cols_ = list(x_train.columns)
        x_disc = self.discretizer.fit_transform(x_train, y_train)
        x_enc = self.encoder.fit_transform(_as_string_frame(x_disc))
        x_enc = _shift_nonnegative(x_enc)
        self.model.fit(x_enc, y_train.to_numpy())
        return self

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        x = frame[self.feature_cols_].copy()
        x_disc = self.discretizer.transform(x)
        x_enc = self.encoder.transform(_as_string_frame(x_disc))
        x_enc = _shift_nonnegative(x_enc)
        return self.model.predict(x_enc)

    def predict_proba(self, frame: pd.DataFrame) -> np.ndarray:
        x = frame[self.feature_cols_].copy()
        x_disc = self.discretizer.transform(x)
        x_enc = self.encoder.transform(_as_string_frame(x_disc))
        x_enc = _shift_nonnegative(x_enc)
        return self.model.predict_proba(x_enc)

    def discretization_report(self) -> pd.DataFrame:
        return self.discretizer.info_frame()

    def params(self) -> dict:
        return {
            "alpha": self.config.alpha,
            "force_alpha": self.config.force_alpha,
            "discretizer": asdict(self.config.discretizer),
        }


def _as_string_frame(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    for col in out.columns:
        out[col] = out[col].astype(str).fillna("__missing__")
    return out


def _shift_nonnegative(values: np.ndarray) -> np.ndarray:
    values = values.astype(int)
    min_value = values.min() if values.size else 0
    if min_value < 0:
        values = values - min_value
    return values

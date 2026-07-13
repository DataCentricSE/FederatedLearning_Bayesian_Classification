from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd
from scipy.stats import entropy as scipy_entropy

from .config import BinningConfig, BinningMetric
from .datasets import infer_numeric_features
from .partitioning import ClientPartition


EPS = 1e-12


@dataclass(frozen=True)
class BinningSpec:
    feature: str
    width: float
    origin: float
    score: float
    metric: str
    n_candidates_evaluated: int
    max_bins: int


@dataclass(frozen=True)
class FederatedBinningResult:
    specs: dict[str, BinningSpec]
    score_table: pd.DataFrame
    feature_ranges: pd.DataFrame


def select_continuous_features(
    frame: pd.DataFrame,
    target_col: str,
    config: BinningConfig,
    exclude: Iterable[str] | None = None,
) -> list[str]:
    candidates = infer_numeric_features(frame, target_col=target_col, exclude=exclude)
    selected = []
    for col in candidates:
        if frame[col].nunique(dropna=True) >= config.n_unique_threshold:
            selected.append(col)
    return selected


def make_width_candidates(value_range: float, config: BinningConfig) -> np.ndarray:
    if not np.isfinite(value_range) or value_range <= 0:
        return np.array([1.0], dtype=float)
    min_width = max(value_range / max(config.max_bins, 1), EPS)
    max_width = max(value_range, min_width)
    if config.n_width_candidates <= 1:
        return np.array([max_width], dtype=float)
    return np.geomspace(min_width, max_width, num=config.n_width_candidates)


def bin_numeric_series(series: pd.Series, width: float, origin: float, max_bins: int | None = None) -> pd.Series:
    if width <= 0:
        raise ValueError("width must be positive.")
    numeric = pd.to_numeric(series, errors="coerce")
    bins = np.floor((numeric - origin) / width).astype("float64")
    bins = np.where(np.isfinite(bins), bins, 0)
    bins = np.maximum(bins, 0)
    if max_bins is not None:
        bins = np.minimum(bins, max_bins - 1)
    return pd.Series(bins.astype("int64"), index=series.index, name=series.name)


def score_binned_feature(
    x_binned: pd.Series,
    y: pd.Series,
    metric: BinningMetric,
    min_samples_per_bin: int = 1,
) -> float:
    data = pd.DataFrame({"x": x_binned, "y": y}).dropna()
    if data.empty or data["x"].nunique() <= 1 or data["y"].nunique() <= 1:
        return 0.0

    counts = pd.crosstab(data["x"], data["y"])
    counts = counts[counts.sum(axis=1) >= max(1, min_samples_per_bin)]
    if counts.empty or len(counts) <= 1:
        return 0.0

    probs = counts.div(counts.sum(axis=1), axis=0).fillna(0.0)
    weights = counts.sum(axis=1) / counts.values.sum()

    if metric == "gini":
        gini = 1.0 - (probs**2).sum(axis=1)
        return float(1.0 - np.average(gini, weights=weights))

    if metric == "entropy":
        max_entropy = np.log(max(2, probs.shape[1]))
        ent = probs.apply(lambda row: scipy_entropy(row.values + EPS), axis=1) / max_entropy
        return float(1.0 - np.average(ent, weights=weights))

    class_scores = []
    for cls in probs.columns:
        p = probs[cls].to_numpy(dtype=float)
        weighted_mean = np.average(p, weights=weights)
        var = np.average((p - weighted_mean) ** 2, weights=weights)
        class_scores.append(max(var, 0.0))

    class_scores_arr = np.asarray(class_scores, dtype=float)
    if metric == "variance":
        return float(np.average(class_scores_arr))
    if metric == "balanced_variance":
        return float(np.mean(class_scores_arr))
    if metric == "balanced_variance_gm":
        return float(np.exp(np.mean(np.log(class_scores_arr + EPS))))

    raise ValueError(f"Unsupported binning metric: {metric}")


def fit_federated_binning(
    partitions: list[ClientPartition],
    target_col: str,
    config: BinningConfig,
    continuous_features: Iterable[str] | None = None,
) -> FederatedBinningResult:
    if not partitions:
        raise ValueError("At least one client partition is required.")

    combined = pd.concat([part.data for part in partitions], ignore_index=True)
    features = list(continuous_features) if continuous_features is not None else select_continuous_features(combined, target_col, config)
    score_rows: list[dict[str, object]] = []
    range_rows: list[dict[str, object]] = []
    specs: dict[str, BinningSpec] = {}

    for feature in features:
        local_mins = []
        local_maxs = []
        for part in partitions:
            values = pd.to_numeric(part.data[feature], errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
            if not values.empty:
                local_mins.append(float(values.min()))
                local_maxs.append(float(values.max()))

        if not local_mins or not local_maxs:
            continue

        origin = max(min(local_mins), config.range_lower)
        upper = min(max(local_maxs), config.range_upper)
        value_range = max(upper - origin, EPS)
        candidates = make_width_candidates(value_range, config)
        range_rows.append({"feature": feature, "origin": origin, "upper": upper, "range": value_range})

        for width in candidates:
            local_scores = []
            for part in partitions:
                min_samples = max(
                    config.min_samples_per_bin_abs,
                    int(np.ceil(len(part.data) * config.min_samples_per_bin_rate)),
                )
                binned = bin_numeric_series(part.data[feature], float(width), origin, max_bins=config.max_bins)
                score = score_binned_feature(binned, part.data[target_col], config.metric, min_samples_per_bin=min_samples)
                local_scores.append(score)
                score_rows.append(
                    {
                        "feature": feature,
                        "width": float(width),
                        "client_id": part.client_id,
                        "score": float(score),
                        "metric": config.metric,
                    }
                )

        feature_scores = pd.DataFrame([row for row in score_rows if row["feature"] == feature])
        if feature_scores.empty:
            continue
        aggregated = feature_scores.groupby("width", as_index=False)["score"].mean()
        best_row = aggregated.loc[aggregated["score"].idxmax()]
        specs[feature] = BinningSpec(
            feature=feature,
            width=float(best_row["width"]),
            origin=float(origin),
            score=float(best_row["score"]),
            metric=config.metric,
            n_candidates_evaluated=int(len(candidates)),
            max_bins=config.max_bins,
        )

    return FederatedBinningResult(
        specs=specs,
        score_table=pd.DataFrame(score_rows),
        feature_ranges=pd.DataFrame(range_rows),
    )


def apply_binning(frame: pd.DataFrame, specs: dict[str, BinningSpec]) -> pd.DataFrame:
    out = frame.copy()
    for feature, spec in specs.items():
        if feature in out.columns:
            out[feature] = bin_numeric_series(out[feature], spec.width, spec.origin, max_bins=spec.max_bins)
    return out


def binning_specs_to_frame(specs: dict[str, BinningSpec]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "feature": spec.feature,
                "width": spec.width,
                "origin": spec.origin,
                "score": spec.score,
                "metric": spec.metric,
                "n_candidates_evaluated": spec.n_candidates_evaluated,
                "max_bins": spec.max_bins,
            }
            for spec in specs.values()
        ]
    )


def aggregate_binning_scores(score_table: pd.DataFrame) -> pd.DataFrame:
    if score_table.empty:
        return pd.DataFrame(columns=["feature", "width", "score_mean", "score_std", "n_clients"])
    out = (
        score_table.groupby(["feature", "width"], as_index=False)
        .agg(score_mean=("score", "mean"), score_std=("score", "std"), n_clients=("client_id", "nunique"))
        .sort_values(["feature", "score_mean"], ascending=[True, False])
    )
    return out

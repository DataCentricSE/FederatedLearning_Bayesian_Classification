from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import DirSignConfig
from .naive_bayes import CategoricalNBCounts, CategoricalNBModel, aggregate_counts


EPS = 1e-12


@dataclass(frozen=True)
class DirSignAggregationResult:
    model: CategoricalNBModel
    history: pd.DataFrame
    final_class_prior: np.ndarray


def aggregate_counting(local_models: list[CategoricalNBCounts]) -> CategoricalNBModel:
    return aggregate_counts(local_models).to_model()


def aggregate_dirsign(local_models: list[CategoricalNBCounts], config: DirSignConfig) -> DirSignAggregationResult:
    """Aggregate local CategoricalNB PMFs with the DirSign update rule.

    This implementation follows the manuscript-level DirSign formulation:
    clients provide class-row-normalized correction directions between their
    local PMFs and the current global PMF. The server aggregates these
    directions with class-support weighting and updates each feature-class PMF
    row. Full local feature-class count tables are not used by this aggregation
    branch.
    """
    if not local_models:
        raise ValueError("At least one local model is required for DirSign aggregation.")

    reference = local_models[0]
    for model in local_models[1:]:
        _validate_compatible_counts(reference, model)

    class_supports = np.asarray([model.class_count.astype(float) for model in local_models])
    total_class_support = class_supports.sum(axis=0)
    class_prior = _project_simplex(total_class_support)

    feature_probs = [
        np.full((len(reference.class_labels), n_cat), 1.0 / n_cat, dtype=float)
        for n_cat in reference.n_categories
    ]
    local_feature_probs = [model.feature_probabilities() for model in local_models]
    history_rows: list[dict[str, float | int]] = []

    for round_idx in range(config.max_rounds):
        previous_features = [arr.copy() for arr in feature_probs]

        for feature_idx, current in enumerate(feature_probs):
            n_classes, n_categories = current.shape
            direction = np.zeros_like(current, dtype=float)

            for class_idx in range(n_classes):
                weighted_sum = np.zeros(n_categories, dtype=float)
                weight_total = 0.0

                for client_idx, local_probs in enumerate(local_feature_probs):
                    support = float(class_supports[client_idx, class_idx])
                    if support <= 0.0:
                        continue
                    diff = local_probs[feature_idx][class_idx, :] - current[class_idx, :]
                    norm = float(np.linalg.norm(diff, ord=2))
                    local_direction = diff / (norm + config.delta)
                    weighted_sum += support * local_direction
                    weight_total += support

                if weight_total > 0.0:
                    direction[class_idx, :] = weighted_sum / weight_total

            updated = current + config.eta * direction
            feature_probs[feature_idx] = _project_rows_to_simplex(updated, lower_bound=config.delta)

        max_abs_update = max(
            float(np.max(np.abs(new - old)))
            for new, old in zip(feature_probs, previous_features)
        )
        mean_abs_update = float(
            np.mean([np.mean(np.abs(new - old)) for new, old in zip(feature_probs, previous_features)])
        )
        numerator = float(
            sum(np.linalg.norm(new - old, ord=2) for new, old in zip(feature_probs, previous_features))
        )
        denominator = float(sum(np.linalg.norm(old, ord=2) for old in previous_features) + config.delta)
        relative_pmf_change = numerator / denominator

        history_rows.append(
            {
                "round": round_idx + 1,
                "max_abs_update": max_abs_update,
                "mean_abs_update": mean_abs_update,
                "relative_pmf_change": relative_pmf_change,
                "eta": config.eta,
                "delta": config.delta,
            }
        )
        if relative_pmf_change < config.convergence_threshold:
            break

    model = CategoricalNBModel(
        class_prior=class_prior,
        feature_prob=feature_probs,
        feature_names=reference.feature_names,
        class_labels=reference.class_labels,
    )
    return DirSignAggregationResult(model=model, history=pd.DataFrame(history_rows), final_class_prior=class_prior)


def _project_simplex(values: np.ndarray) -> np.ndarray:
    clipped = np.clip(np.asarray(values, dtype=float), EPS, None)
    total = clipped.sum()
    if total <= 0.0:
        return np.full_like(clipped, 1.0 / len(clipped), dtype=float)
    return clipped / total


def _project_rows_to_simplex(values: np.ndarray, lower_bound: float = EPS) -> np.ndarray:
    clipped = np.clip(np.asarray(values, dtype=float), max(lower_bound, EPS), None)
    row_sums = clipped.sum(axis=1, keepdims=True)
    return clipped / np.maximum(row_sums, EPS)


def _validate_compatible_counts(reference: CategoricalNBCounts, model: CategoricalNBCounts) -> None:
    if reference.feature_names != model.feature_names:
        raise ValueError("Local models have different feature order or feature names.")
    if not np.array_equal(reference.class_labels, model.class_labels):
        raise ValueError("Local models have different class labels.")
    if reference.n_categories != model.n_categories:
        raise ValueError("Local models have different category dimensions.")

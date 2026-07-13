from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Iterable

import pandas as pd

from .config import HashingConfig


MISSING_TOKEN = "<NBFL_MISSING>"


@dataclass(frozen=True)
class HashingSummary:
    n_hash_features: int
    hashed_columns: list[str]
    unique_input_values: dict[str, int]
    unique_hash_values: dict[str, int]
    estimated_collisions: dict[str, int]


def sha256_hash_to_int(value: object, n_hash_features: int, namespace: str | None = None) -> int:
    if n_hash_features <= 0:
        raise ValueError("n_hash_features must be positive.")
    token = MISSING_TOKEN if pd.isna(value) else str(value)
    if namespace:
        token = f"{namespace}::{token}"
    digest = hashlib.sha256(token.encode("utf-8")).hexdigest()
    return int(digest, 16) % n_hash_features


def hash_series(series: pd.Series, config: HashingConfig, include_column_name: bool = True) -> pd.Series:
    if config.algorithm != "sha256":
        raise ValueError(f"Unsupported hashing algorithm: {config.algorithm}")
    namespace = series.name if include_column_name else None
    return series.map(lambda value: sha256_hash_to_int(value, config.n_hash_features, namespace)).astype("int64")


def hash_categorical_columns(
    frame: pd.DataFrame,
    columns: Iterable[str],
    config: HashingConfig,
    include_column_name: bool = True,
) -> tuple[pd.DataFrame, HashingSummary]:
    out = frame.copy()
    hashed_columns = [col for col in columns if col in out.columns]
    unique_input_values: dict[str, int] = {}
    unique_hash_values: dict[str, int] = {}
    estimated_collisions: dict[str, int] = {}

    for col in hashed_columns:
        original = out[col].fillna(MISSING_TOKEN).astype(str)
        hashed = hash_series(out[col], config, include_column_name=include_column_name)
        out[col] = hashed
        unique_input_values[col] = int(original.nunique(dropna=False))
        unique_hash_values[col] = int(hashed.nunique(dropna=False))
        estimated_collisions[col] = max(0, unique_input_values[col] - unique_hash_values[col])

    summary = HashingSummary(
        n_hash_features=config.n_hash_features,
        hashed_columns=hashed_columns,
        unique_input_values=unique_input_values,
        unique_hash_values=unique_hash_values,
        estimated_collisions=estimated_collisions,
    )
    return out, summary


def hashing_summary_to_frame(summary: HashingSummary) -> pd.DataFrame:
    rows = []
    for col in summary.hashed_columns:
        rows.append(
            {
                "feature": col,
                "n_hash_features": summary.n_hash_features,
                "unique_input_values": summary.unique_input_values.get(col, 0),
                "unique_hash_values": summary.unique_hash_values.get(col, 0),
                "estimated_collisions": summary.estimated_collisions.get(col, 0),
            }
        )
    return pd.DataFrame(rows)

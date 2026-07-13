from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import pandas as pd

from .binning import BinningSpec, apply_binning
from .config import HashingConfig
from .datasets import infer_categorical_features
from .hashing import HashingSummary, hash_categorical_columns
from .naive_bayes import ensure_nonnegative_integer_frame


@dataclass(frozen=True)
class PreprocessingResult:
    frame: pd.DataFrame
    hashed_columns: list[str]
    binned_columns: list[str]
    hashing_summary: HashingSummary | None


def transform_for_categorical_nb(
    frame: pd.DataFrame,
    target_col: str,
    binning_specs: dict[str, BinningSpec] | None,
    hashing_config: HashingConfig,
    columns_to_hash: Iterable[str] | None = None,
    include_column_name_in_hash: bool = True,
) -> PreprocessingResult:
    out = frame.copy()
    specs = binning_specs or {}
    if specs:
        out = apply_binning(out, specs)

    binned_columns = [col for col in specs if col in out.columns]
    if columns_to_hash is None:
        columns_to_hash = [col for col in out.columns if col != target_col and col not in binned_columns]
    else:
        columns_to_hash = [col for col in columns_to_hash if col in out.columns and col != target_col]

    if columns_to_hash:
        out, hashing_summary = hash_categorical_columns(
            out,
            columns_to_hash,
            hashing_config,
            include_column_name=include_column_name_in_hash,
        )
    else:
        hashing_summary = None

    feature_cols = [col for col in out.columns if col != target_col]
    out[feature_cols] = ensure_nonnegative_integer_frame(out[feature_cols])
    return PreprocessingResult(
        frame=out,
        hashed_columns=list(columns_to_hash),
        binned_columns=binned_columns,
        hashing_summary=hashing_summary,
    )


def infer_hash_columns_after_binning(
    frame: pd.DataFrame,
    target_col: str,
    binning_specs: dict[str, BinningSpec],
) -> list[str]:
    binned = set(binning_specs.keys())
    return [col for col in frame.columns if col != target_col and col not in binned]

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from .config import DatasetConfig, SplitConfig


@dataclass(frozen=True)
class DatasetBundle:
    name: str
    frame: pd.DataFrame
    target_col: str
    feature_cols: list[str]
    class_names: list[str]
    label_encoder: LabelEncoder


@dataclass(frozen=True)
class DataSplit:
    train: pd.DataFrame
    validation: pd.DataFrame | None
    test: pd.DataFrame
    target_col: str
    feature_cols: list[str]
    class_names: list[str]
    label_encoder: LabelEncoder


NUMERIC_DTYPES = ("int16", "int32", "int64", "float16", "float32", "float64", "uint8", "uint16", "uint32", "uint64")


def load_csv_dataset(config: DatasetConfig) -> DatasetBundle:
    frame = pd.read_csv(config.path)
    return prepare_dataset(frame, config)


def prepare_dataset(frame: pd.DataFrame, config: DatasetConfig) -> DatasetBundle:
    if config.target_col not in frame.columns:
        raise ValueError(f"Target column not found: {config.target_col}")

    frame = frame.copy()
    drop_cols = [c for c in config.drop_cols if c in frame.columns and c != config.target_col]
    if drop_cols:
        frame = frame.drop(columns=drop_cols)

    label_encoder = LabelEncoder()
    frame[config.target_col] = label_encoder.fit_transform(frame[config.target_col].astype(str))
    feature_cols = [c for c in frame.columns if c != config.target_col]
    class_names = label_encoder.classes_.astype(str).tolist()

    return DatasetBundle(
        name=config.name,
        frame=frame,
        target_col=config.target_col,
        feature_cols=feature_cols,
        class_names=class_names,
        label_encoder=label_encoder,
    )


def make_train_validation_test_split(bundle: DatasetBundle, config: SplitConfig) -> DataSplit:
    y = bundle.frame[bundle.target_col]
    stratify_y = y if config.stratify and y.nunique() > 1 else None

    train_val, test = train_test_split(
        bundle.frame,
        test_size=config.test_size,
        random_state=config.random_state,
        stratify=stratify_y,
    )

    validation = None
    train = train_val
    if config.validation_size and config.validation_size > 0:
        y_train_val = train_val[bundle.target_col]
        stratify_train_val = y_train_val if config.stratify and y_train_val.nunique() > 1 else None
        relative_val_size = config.validation_size / (1.0 - config.test_size)
        train, validation = train_test_split(
            train_val,
            test_size=relative_val_size,
            random_state=config.random_state,
            stratify=stratify_train_val,
        )

    return DataSplit(
        train=train.reset_index(drop=True),
        validation=None if validation is None else validation.reset_index(drop=True),
        test=test.reset_index(drop=True),
        target_col=bundle.target_col,
        feature_cols=bundle.feature_cols,
        class_names=bundle.class_names,
        label_encoder=bundle.label_encoder,
    )


def split_xy(frame: pd.DataFrame, target_col: str, drop_cols: Iterable[str] | None = None) -> tuple[pd.DataFrame, pd.Series]:
    drop = set(drop_cols or []) | {target_col}
    x = frame.drop(columns=[c for c in drop if c in frame.columns])
    y = frame[target_col]
    return x, y


def infer_numeric_features(frame: pd.DataFrame, target_col: str, exclude: Iterable[str] | None = None) -> list[str]:
    excluded = set(exclude or []) | {target_col}
    return [c for c in frame.columns if c not in excluded and str(frame[c].dtype) in NUMERIC_DTYPES]


def infer_categorical_features(frame: pd.DataFrame, target_col: str, exclude: Iterable[str] | None = None) -> list[str]:
    excluded = set(exclude or []) | {target_col}
    return [c for c in frame.columns if c not in excluded and c not in infer_numeric_features(frame, target_col, excluded)]


def coerce_categorical_to_codes(frame: pd.DataFrame, columns: Iterable[str]) -> pd.DataFrame:
    out = frame.copy()
    for col in columns:
        if col in out.columns:
            out[col] = pd.Categorical(out[col].astype(str)).codes.astype(int)
    return out


def validate_no_missing_target(frame: pd.DataFrame, target_col: str) -> None:
    if frame[target_col].isna().any():
        raise ValueError(f"Missing target values found in {target_col}")


def class_distribution(frame: pd.DataFrame, target_col: str, class_names: list[str] | None = None) -> pd.Series:
    counts = frame[target_col].value_counts().sort_index()
    if class_names is not None and len(class_names) == len(counts.index):
        counts.index = class_names
    return counts

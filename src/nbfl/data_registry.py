from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
from sklearn.datasets import fetch_covtype, load_breast_cancer

from .config import DatasetConfig
from .io import ensure_dir, save_json


@dataclass(frozen=True)
class DatasetSource:
    name: str
    display_name: str
    target_col: str
    source_type: str
    primary_url: str
    citation_hint: str
    expected_rows: int | None = None
    expected_features: int | None = None
    local_filename: str | None = None
    requires_kaggle: bool = False
    drop_cols: tuple[str, ...] = ()

    def to_config(self, data_dir: str | Path) -> DatasetConfig:
        filename = self.local_filename or f"{self.name}.csv"
        return DatasetConfig(
            name=self.name,
            path=Path(data_dir) / "processed" / filename,
            target_col=self.target_col,
            drop_cols=self.drop_cols,
        )


ADULT_COLUMNS = [
    "age",
    "workclass",
    "fnlwgt",
    "education",
    "education_num",
    "marital_status",
    "occupation",
    "relationship",
    "race",
    "sex",
    "capital_gain",
    "capital_loss",
    "hours_per_week",
    "native_country",
    "income",
]

DATASET_REGISTRY: dict[str, DatasetSource] = {
    "adult_income": DatasetSource(
        name="adult_income",
        display_name="Adult Income",
        target_col="income",
        source_type="uci",
        primary_url="https://archive.ics.uci.edu/dataset/2/adult",
        citation_hint="Becker, Barry and Kohavi, Ronny. Adult. UCI Machine Learning Repository.",
        expected_rows=48842,
        expected_features=14,
        local_filename="adult_income.csv",
    ),
    "breast_cancer": DatasetSource(
        name="breast_cancer",
        display_name="Breast Cancer Wisconsin Diagnostic",
        target_col="target",
        source_type="sklearn_uci",
        primary_url="https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic",
        citation_hint="Street, Wolberg and Mangasarian. Nuclear feature extraction for breast tumor diagnosis.",
        expected_rows=569,
        expected_features=30,
        local_filename="breast_cancer.csv",
    ),
    "credit_score": DatasetSource(
        name="credit_score",
        display_name="Credit Score Classification",
        target_col="Credit_Score",
        source_type="kaggle",
        primary_url="https://www.kaggle.com/datasets/parisrohan/credit-score-classification",
        citation_hint="Paris, R. Credit Score Classification Dataset. Kaggle.",
        expected_rows=100000,
        expected_features=None,
        local_filename="credit_score.csv",
        requires_kaggle=True,
        drop_cols=("ID", "Customer_ID", "Name", "SSN"),
    ),
    "cover_type": DatasetSource(
        name="cover_type",
        display_name="Forest Cover Type",
        target_col="Cover_Type",
        source_type="sklearn_uci",
        primary_url="https://archive.ics.uci.edu/dataset/31/covertype",
        citation_hint="Blackard and Dean. Covertype. UCI Machine Learning Repository.",
        expected_rows=581012,
        expected_features=54,
        local_filename="cover_type.csv",
    ),
}


def registry_as_frame() -> pd.DataFrame:
    return pd.DataFrame([asdict(source) for source in DATASET_REGISTRY.values()])


def save_registry(data_dir: str | Path) -> Path:
    out_dir = ensure_dir(Path(data_dir) / "metadata")
    path = out_dir / "dataset_registry.json"
    save_json({name: asdict(source) for name, source in DATASET_REGISTRY.items()}, path)
    registry_as_frame().to_csv(out_dir / "dataset_registry.csv", index=False)
    return path


def get_dataset_source(name: str) -> DatasetSource:
    try:
        return DATASET_REGISTRY[name]
    except KeyError as exc:
        available = ", ".join(sorted(DATASET_REGISTRY))
        raise KeyError(f"Unknown dataset '{name}'. Available datasets: {available}") from exc


def get_dataset_config(name: str, data_dir: str | Path = "data") -> DatasetConfig:
    return get_dataset_source(name).to_config(data_dir)


def download_dataset(name: str, data_dir: str | Path = "data", overwrite: bool = False) -> Path:
    source = get_dataset_source(name)
    downloader = _DOWNLOADERS.get(name)
    if downloader is None:
        raise ValueError(f"No downloader registered for dataset: {name}")

    data_dir = Path(data_dir)
    ensure_dir(data_dir / "raw")
    ensure_dir(data_dir / "processed")
    save_registry(data_dir)

    output_path = data_dir / "processed" / (source.local_filename or f"{name}.csv")
    if output_path.exists() and not overwrite:
        return output_path

    frame = downloader(data_dir)
    if source.target_col not in frame.columns:
        raise ValueError(f"Downloaded dataset '{name}' does not contain target column '{source.target_col}'.")

    frame.to_csv(output_path, index=False)
    _write_dataset_profile(frame, source, data_dir / "metadata" / f"{name}_profile.json")
    return output_path


def download_all(data_dir: str | Path = "data", overwrite: bool = False, include_kaggle: bool = True) -> dict[str, str]:
    paths: dict[str, str] = {}
    for name, source in DATASET_REGISTRY.items():
        if source.requires_kaggle and not include_kaggle:
            paths[name] = "SKIPPED_REQUIRES_KAGGLE"
            continue
        try:
            paths[name] = str(download_dataset(name, data_dir=data_dir, overwrite=overwrite))
        except Exception as exc:  # intentional: downloader should continue with the other datasets
            paths[name] = f"FAILED: {type(exc).__name__}: {exc}"
    save_json(paths, Path(data_dir) / "metadata" / "download_report.json")
    return paths


def _download_adult_income(data_dir: Path) -> pd.DataFrame:
    raw_dir = ensure_dir(data_dir / "raw" / "adult_income")
    train_url = "https://archive.ics.uci.edu/ml/machine-learning-databases/adult/adult.data"
    test_url = "https://archive.ics.uci.edu/ml/machine-learning-databases/adult/adult.test"

    train = pd.read_csv(train_url, header=None, names=ADULT_COLUMNS, na_values="?", skipinitialspace=True)
    test = pd.read_csv(test_url, header=None, names=ADULT_COLUMNS, na_values="?", skipinitialspace=True, skiprows=1)
    frame = pd.concat([train, test], ignore_index=True)
    frame["income"] = frame["income"].astype(str).str.replace(".", "", regex=False).str.strip()
    frame = frame.replace("?", np.nan).dropna().reset_index(drop=True)
    frame.to_csv(raw_dir / "adult_merged_clean.csv", index=False)
    return frame


def _download_breast_cancer(data_dir: Path) -> pd.DataFrame:
    raw_dir = ensure_dir(data_dir / "raw" / "breast_cancer")
    dataset = load_breast_cancer(as_frame=True)
    frame = dataset.frame.copy()
    frame.columns = [str(c).replace(" ", "_") for c in frame.columns]
    frame.to_csv(raw_dir / "breast_cancer_sklearn.csv", index=False)
    return frame


def _download_cover_type(data_dir: Path) -> pd.DataFrame:
    raw_dir = ensure_dir(data_dir / "raw" / "cover_type")
    dataset = fetch_covtype(data_home=str(raw_dir), as_frame=True, download_if_missing=True)
    frame = dataset.frame.copy()
    target_name = dataset.target.name or "Cover_Type"
    if target_name != "Cover_Type":
        frame = frame.rename(columns={target_name: "Cover_Type"})
    elif "target" in frame.columns and "Cover_Type" not in frame.columns:
        frame = frame.rename(columns={"target": "Cover_Type"})
    frame.to_csv(raw_dir / "cover_type_sklearn.csv", index=False)
    return frame


def _download_credit_score(data_dir: Path) -> pd.DataFrame:
    raw_dir = ensure_dir(data_dir / "raw" / "credit_score")
    try:
        import kagglehub  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "Credit Score is hosted on Kaggle. Install kagglehub or download "
            "https://www.kaggle.com/datasets/parisrohan/credit-score-classification manually "
            "and place train.csv under data/raw/credit_score/train.csv."
        ) from exc

    dataset_path = Path(kagglehub.dataset_download("parisrohan/credit-score-classification"))
    candidates = list(dataset_path.rglob("train.csv"))
    if not candidates:
        raise FileNotFoundError(f"Kaggle dataset downloaded, but train.csv was not found under {dataset_path}")
    frame = pd.read_csv(candidates[0])
    frame.to_csv(raw_dir / "train.csv", index=False)
    return frame


def _write_dataset_profile(frame: pd.DataFrame, source: DatasetSource, path: Path) -> None:
    target_counts = frame[source.target_col].astype(str).value_counts(dropna=False).to_dict()
    profile = {
        "name": source.name,
        "display_name": source.display_name,
        "source_type": source.source_type,
        "primary_url": source.primary_url,
        "rows": int(len(frame)),
        "columns": int(frame.shape[1]),
        "feature_columns": int(frame.shape[1] - 1),
        "target_col": source.target_col,
        "target_counts": {str(k): int(v) for k, v in target_counts.items()},
        "missing_values_total": int(frame.isna().sum().sum()),
    }
    save_json(profile, path)


_DOWNLOADERS: dict[str, Callable[[Path], pd.DataFrame]] = {
    "adult_income": _download_adult_income,
    "breast_cancer": _download_breast_cancer,
    "credit_score": _download_credit_score,
    "cover_type": _download_cover_type,
}

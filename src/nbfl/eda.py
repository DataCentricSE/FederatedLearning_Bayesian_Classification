from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch
from sklearn.feature_selection import mutual_info_classif

from .datasets import infer_categorical_features, infer_numeric_features
from .io import ensure_dir, save_dataframe, save_json
from .plotting import apply_publication_style, plot_correlation_heatmap_from_matrix, save_current_figure


@dataclass(frozen=True)
class EDAConfig:
    top_numeric: int = 6
    top_categorical: int = 4
    max_corr_features: int = 16
    max_cardinality_plot: int = 20
    random_state: int = 42


def dataset_overview(frame: pd.DataFrame, target_col: str) -> pd.DataFrame:
    numeric_cols = infer_numeric_features(frame, target_col)
    categorical_cols = infer_categorical_features(frame, target_col)
    return pd.DataFrame(
        [
            {
                "n_rows": len(frame),
                "n_columns": frame.shape[1],
                "n_features": frame.shape[1] - 1,
                "target_col": target_col,
                "n_classes": int(frame[target_col].nunique(dropna=True)),
                "n_numeric_features": len(numeric_cols),
                "n_categorical_features": len(categorical_cols),
                "missing_cells": int(frame.isna().sum().sum()),
                "missing_cell_rate": float(frame.isna().sum().sum() / max(frame.size, 1)),
                "duplicated_rows": int(frame.duplicated().sum()),
            }
        ]
    )


def class_distribution_table(frame: pd.DataFrame, target_col: str, class_names: list[str] | None = None) -> pd.DataFrame:
    counts = frame[target_col].value_counts(dropna=False).sort_index()
    labels = [_class_label(v, class_names) for v in counts.index]
    total = counts.sum()
    return pd.DataFrame(
        {
            "class_id": counts.index.astype(str),
            "class_label": labels,
            "count": counts.to_numpy(dtype=int),
            "share": counts.to_numpy(dtype=float) / max(float(total), 1.0),
        }
    )


def missingness_table(frame: pd.DataFrame) -> pd.DataFrame:
    missing = frame.isna().sum().sort_values(ascending=False)
    return pd.DataFrame(
        {
            "feature": missing.index,
            "missing_count": missing.to_numpy(dtype=int),
            "missing_rate": missing.to_numpy(dtype=float) / max(len(frame), 1),
        }
    )


def numeric_summary_table(frame: pd.DataFrame, target_col: str) -> pd.DataFrame:
    cols = infer_numeric_features(frame, target_col)
    rows = []
    for col in cols:
        s = pd.to_numeric(frame[col], errors="coerce")
        rows.append(
            {
                "feature": col,
                "dtype": str(frame[col].dtype),
                "n_unique": int(s.nunique(dropna=True)),
                "missing_rate": float(s.isna().mean()),
                "mean": float(s.mean()) if s.notna().any() else np.nan,
                "std": float(s.std()) if s.notna().any() else np.nan,
                "min": float(s.min()) if s.notna().any() else np.nan,
                "q25": float(s.quantile(0.25)) if s.notna().any() else np.nan,
                "median": float(s.median()) if s.notna().any() else np.nan,
                "q75": float(s.quantile(0.75)) if s.notna().any() else np.nan,
                "max": float(s.max()) if s.notna().any() else np.nan,
            }
        )
    return pd.DataFrame(rows)


def categorical_summary_table(frame: pd.DataFrame, target_col: str) -> pd.DataFrame:
    cols = infer_categorical_features(frame, target_col)
    rows = []
    for col in cols:
        s = frame[col]
        mode = s.mode(dropna=True)
        vc = s.value_counts(dropna=True)
        rows.append(
            {
                "feature": col,
                "dtype": str(frame[col].dtype),
                "n_unique": int(s.nunique(dropna=True)),
                "missing_rate": float(s.isna().mean()),
                "most_frequent_value": None if mode.empty else str(mode.iloc[0]),
                "most_frequent_count": int(vc.iloc[0]) if len(vc) > 0 else 0,
                "most_frequent_share": float(vc.iloc[0] / max(s.notna().sum(), 1)) if len(vc) > 0 else 0.0,
            }
        )
    return pd.DataFrame(rows)


def feature_relevance_table(
    frame: pd.DataFrame,
    target_col: str,
    max_features: int | None = None,
    random_state: int = 42,
) -> pd.DataFrame:
    feature_cols = [c for c in frame.columns if c != target_col]
    if max_features is not None and len(feature_cols) > max_features:
        feature_cols = feature_cols[:max_features]

    numeric_cols = set(infer_numeric_features(frame, target_col))
    x_parts = []
    discrete_mask = []
    for col in feature_cols:
        if col in numeric_cols:
            s = pd.to_numeric(frame[col], errors="coerce")
            fill = s.median() if s.notna().any() else 0.0
            x_parts.append(s.fillna(fill).to_numpy(dtype=float))
            discrete_mask.append(False)
        else:
            codes = pd.Categorical(frame[col].astype(str).fillna("__missing__")).codes.astype(float)
            x_parts.append(codes)
            discrete_mask.append(True)

    if not x_parts:
        return pd.DataFrame(columns=["feature", "mutual_information", "feature_type", "n_unique"])

    x = np.vstack(x_parts).T
    y = frame[target_col].to_numpy()
    mi = mutual_info_classif(x, y, discrete_features=discrete_mask, random_state=random_state)
    return pd.DataFrame(
        {
            "feature": feature_cols,
            "mutual_information": mi,
            "feature_type": ["numeric" if c in numeric_cols else "categorical" for c in feature_cols],
            "n_unique": [int(frame[c].nunique(dropna=True)) for c in feature_cols],
        }
    ).sort_values("mutual_information", ascending=False)


def plot_dataset_overview_panel(overview: pd.DataFrame, title: str = "Dataset overview") -> plt.Figure:
    apply_publication_style()
    row = overview.iloc[0].to_dict() if not overview.empty else {}
    items = [
        ("Rows", row.get("n_rows", "-")),
        ("Features", row.get("n_features", "-")),
        ("Classes", row.get("n_classes", "-")),
        ("Numeric", row.get("n_numeric_features", "-")),
        ("Categorical", row.get("n_categorical_features", "-")),
        ("Missing rate", f"{row.get('missing_cell_rate', 0):.2%}" if row else "-"),
    ]

    fig, ax = plt.subplots(figsize=(9.0, 2.8))
    ax.axis("off")
    ax.set_title(title, pad=12)
    x_positions = np.linspace(0.08, 0.92, len(items))
    colors = plt.get_cmap("Blues")(np.linspace(0.35, 0.80, len(items)))
    for x, (label, value), color in zip(x_positions, items, colors):
        ax.text(
            x,
            0.58,
            str(value),
            ha="center",
            va="center",
            fontsize=15,
            fontweight="semibold",
            color="#0B2D42",
            bbox={"boxstyle": "round,pad=0.45", "facecolor": color, "edgecolor": "#D0D7DE"},
        )
        ax.text(x, 0.26, label, ha="center", va="center", fontsize=9, color="#202020")
    fig.tight_layout()
    return fig


def plot_class_distribution(class_table: pd.DataFrame, title: str = "Class distribution") -> plt.Figure:
    apply_publication_style()
    data = class_table.sort_values("count", ascending=False).copy()
    labels = data["class_label"].astype(str).to_list()
    values = data["count"].astype(float).to_numpy()
    shares = data["share"].astype(float).to_numpy()

    fig, ax = plt.subplots(figsize=(max(7.0, 0.6 * len(data) + 3.0), 4.8))
    colors = _value_colors(shares, "YlGnBu", lower=0.35, upper=0.88)
    ax.bar(labels, values, color=colors, edgecolor="#303030", linewidth=0.4)
    ax.set_title(title)
    ax.set_xlabel("Class")
    ax.set_ylabel("Count")
    ax.tick_params(axis="x", rotation=45)
    ax.grid(axis="y", alpha=0.30)
    offset = max(values) * 0.01 if len(values) and max(values) > 0 else 0.02
    for patch, share in zip(ax.patches, shares):
        ax.text(
            patch.get_x() + patch.get_width() / 2,
            patch.get_height() + offset,
            f"{share:.1%}",
            ha="center",
            va="bottom",
            fontsize=8,
        )
    fig.tight_layout()
    return fig


def plot_missingness(missing_table: pd.DataFrame, title: str = "Missingness by feature", top_n: int = 25) -> plt.Figure:
    apply_publication_style()
    data = missing_table[missing_table["missing_count"] > 0].head(top_n).copy()
    if data.empty:
        fig, ax = plt.subplots(figsize=(8.0, 3.4))
        ax.axis("off")
        ax.set_title(title)
        ax.text(
            0.5,
            0.5,
            "No missing values detected.",
            ha="center",
            va="center",
            fontsize=11,
            bbox={"boxstyle": "round,pad=0.6", "facecolor": "#EEF6EF", "edgecolor": "#9CC59F"},
        )
        fig.tight_layout()
        return fig

    fig, ax = plt.subplots(figsize=(max(8.0, 0.35 * len(data) + 5.0), 4.8))
    values = data["missing_rate"].astype(float).to_numpy()
    ax.bar(data["feature"].astype(str), values, color=_value_colors(values, "Oranges", lower=0.35, upper=0.85), edgecolor="#303030", linewidth=0.4)
    ax.set_title(title)
    ax.set_xlabel("Feature")
    ax.set_ylabel("Missing rate")
    ax.tick_params(axis="x", rotation=60)
    ax.grid(axis="y", alpha=0.30)
    fig.tight_layout()
    return fig


def plot_feature_relevance(relevance: pd.DataFrame, title: str = "Feature relevance by mutual information", top_n: int = 20) -> plt.Figure:
    apply_publication_style()
    data = relevance.head(top_n).sort_values("mutual_information", ascending=True)
    if data.empty:
        fig, ax = plt.subplots(figsize=(8.0, 3.4))
        ax.axis("off")
        ax.set_title(title)
        ax.text(0.5, 0.5, "No feature-relevance values available.", ha="center", va="center")
        fig.tight_layout()
        return fig

    color_map = {"numeric": "#1F77B4", "categorical": "#FF7F0E"}
    colors = [color_map.get(t, "#6C757D") for t in data["feature_type"]]
    fig, ax = plt.subplots(figsize=(8.5, max(4.8, 0.33 * len(data) + 2.0)))
    ax.barh(data["feature"].astype(str), data["mutual_information"].astype(float), color=colors, edgecolor="#303030", linewidth=0.35)
    ax.set_title(title)
    ax.set_xlabel("Mutual information")
    ax.set_ylabel("Feature")
    ax.grid(axis="x", alpha=0.30)
    legend_items = [Patch(facecolor=color_map["numeric"], label="Numeric"), Patch(facecolor=color_map["categorical"], label="Categorical")]
    present_types = set(data["feature_type"].astype(str))
    ax.legend(handles=[item for item in legend_items if item.get_label().lower() in present_types], frameon=False, loc="lower right")
    fig.tight_layout()
    return fig


def plot_numeric_correlation_heatmap(
    frame: pd.DataFrame,
    target_col: str,
    features: Iterable[str],
    title: str = "Numeric feature correlation",
) -> plt.Figure:
    cols = [c for c in features if c in frame.columns and c != target_col]
    if len(cols) < 2:
        apply_publication_style()
        fig, ax = plt.subplots(figsize=(8.0, 3.4))
        ax.axis("off")
        ax.set_title(title)
        ax.text(0.5, 0.5, "Not enough numeric features for a correlation heatmap.", ha="center", va="center")
        fig.tight_layout()
        return fig

    corr = frame[cols].apply(pd.to_numeric, errors="coerce").corr()
    return plot_correlation_heatmap_from_matrix(corr, title=title)


def plot_numeric_boxplots_by_class(
    frame: pd.DataFrame,
    target_col: str,
    features: Iterable[str],
    class_names: list[str] | None = None,
    title: str = "Top numeric features by class",
) -> list[tuple[str, plt.Figure]]:
    apply_publication_style()
    figures = []
    y = frame[target_col]
    classes = sorted(pd.Series(y).dropna().unique())
    class_colors = _palette(len(classes), "Set2")
    for feature in features:
        if feature not in frame.columns:
            continue
        values_by_class = []
        labels = []
        colors = []
        for idx, cls in enumerate(classes):
            values = pd.to_numeric(frame.loc[y == cls, feature], errors="coerce").dropna().to_numpy()
            if values.size:
                values_by_class.append(values)
                labels.append(_class_label(cls, class_names))
                colors.append(class_colors[idx])
        if not values_by_class:
            continue
        fig, ax = plt.subplots(figsize=(max(7.0, 0.55 * len(labels) + 3.0), 4.5))
        box = ax.boxplot(values_by_class, labels=labels, showfliers=False, patch_artist=True)
        for patch, color in zip(box["boxes"], colors):
            patch.set_facecolor(color)
            patch.set_edgecolor("#303030")
            patch.set_alpha(0.85)
        for median in box["medians"]:
            median.set_color("#1A1A1A")
            median.set_linewidth(1.4)
        ax.set_title(f"{title}: {feature}")
        ax.set_xlabel("Class")
        ax.set_ylabel(feature)
        ax.tick_params(axis="x", rotation=45)
        ax.grid(axis="y", alpha=0.30)
        fig.tight_layout()
        figures.append((feature, fig))
    return figures


def plot_categorical_target_distribution(
    frame: pd.DataFrame,
    target_col: str,
    feature: str,
    class_names: list[str] | None = None,
    max_categories: int = 12,
) -> plt.Figure:
    apply_publication_style()
    if feature not in frame.columns:
        fig, ax = plt.subplots(figsize=(8.0, 3.4))
        ax.axis("off")
        ax.set_title(f"Categorical distribution: {feature}")
        ax.text(0.5, 0.5, "Feature not found.", ha="center", va="center")
        fig.tight_layout()
        return fig

    data = frame[[feature, target_col]].copy()
    data[feature] = data[feature].astype(str).fillna("__missing__")
    top_categories = data[feature].value_counts().head(max_categories).index
    data.loc[~data[feature].isin(top_categories), feature] = "__other__"
    table = pd.crosstab(data[feature], data[target_col], normalize="index")
    table = table.sort_index()
    table.columns = [_class_label(c, class_names) for c in table.columns]

    fig, ax = plt.subplots(figsize=(max(8.5, 0.55 * len(table) + 4.0), 4.8))
    bottom = np.zeros(len(table))
    x = np.arange(len(table))
    colors = _palette(len(table.columns), "tab20")
    for col, color in zip(table.columns, colors):
        values = table[col].to_numpy(dtype=float)
        ax.bar(x, values, bottom=bottom, label=str(col), color=color, edgecolor="white", linewidth=0.35)
        bottom += values
    ax.set_ylim(0, 1.0)
    ax.set_title(f"Class composition by {feature}")
    ax.set_xlabel(feature)
    ax.set_ylabel("Class share within category")
    ax.set_xticks(x)
    ax.set_xticklabels(table.index.astype(str), rotation=60, ha="right")
    ax.legend(title="Class", bbox_to_anchor=(1.02, 1.0), loc="upper left", frameon=False)
    ax.grid(axis="y", alpha=0.30)
    fig.tight_layout()
    return fig


def run_dataset_eda(
    frame: pd.DataFrame,
    target_col: str,
    output_dir: str | Path,
    dataset_name: str,
    class_names: list[str] | None = None,
    config: EDAConfig | None = None,
) -> dict[str, str]:
    cfg = config or EDAConfig()
    out = Path(output_dir)
    for sub in ["tables", "figures", "params"]:
        ensure_dir(out / sub)

    overview = dataset_overview(frame, target_col)
    class_table = class_distribution_table(frame, target_col, class_names)
    missing = missingness_table(frame)
    numeric = numeric_summary_table(frame, target_col)
    categorical = categorical_summary_table(frame, target_col)
    relevance = feature_relevance_table(frame, target_col, random_state=cfg.random_state)

    save_dataframe(overview, out / "tables" / "dataset_overview.csv")
    save_dataframe(class_table, out / "tables" / "class_distribution.csv")
    save_dataframe(missing, out / "tables" / "missingness.csv")
    save_dataframe(numeric, out / "tables" / "numeric_summary.csv")
    save_dataframe(categorical, out / "tables" / "categorical_summary.csv")
    save_dataframe(relevance, out / "tables" / "feature_relevance_mutual_information.csv")
    save_json({"dataset": dataset_name, "target_col": target_col, "eda_config": cfg.__dict__}, out / "params" / "eda_params.json")

    plot_dataset_overview_panel(overview, title=f"{dataset_name} — dataset overview")
    save_current_figure(out / "figures" / "dataset_overview_panel.png")
    plot_class_distribution(class_table, title=f"{dataset_name} — class distribution")
    save_current_figure(out / "figures" / "class_distribution.png")
    plot_missingness(missing, title=f"{dataset_name} — missingness")
    save_current_figure(out / "figures" / "missingness.png")
    plot_feature_relevance(relevance, title=f"{dataset_name} — feature relevance", top_n=20)
    save_current_figure(out / "figures" / "feature_relevance_mutual_information.png")

    top_numeric = relevance[relevance["feature_type"] == "numeric"]["feature"].head(cfg.top_numeric).tolist()
    if not top_numeric:
        top_numeric = numeric.sort_values("n_unique", ascending=False)["feature"].head(cfg.top_numeric).tolist() if not numeric.empty else []
    corr_features = relevance[relevance["feature_type"] == "numeric"]["feature"].head(cfg.max_corr_features).tolist()
    plot_numeric_correlation_heatmap(frame, target_col, corr_features, title=f"{dataset_name} — top numeric feature correlation")
    save_current_figure(out / "figures" / "numeric_correlation_top_features.png")

    for feature, _fig in plot_numeric_boxplots_by_class(frame, target_col, top_numeric, class_names, title=f"{dataset_name} — numeric feature by class"):
        safe = _safe_name(feature)
        save_current_figure(out / "figures" / f"numeric_boxplot_by_class__{safe}.png")

    top_categorical = relevance[relevance["feature_type"] == "categorical"]["feature"].head(cfg.top_categorical).tolist()
    if not top_categorical and not categorical.empty:
        top_categorical = categorical.sort_values("n_unique", ascending=False)["feature"].head(cfg.top_categorical).tolist()
    for feature in top_categorical:
        plot_categorical_target_distribution(frame, target_col, feature, class_names=class_names)
        save_current_figure(out / "figures" / f"categorical_target_distribution__{_safe_name(feature)}.png")

    return {
        "dataset": dataset_name,
        "output_dir": str(out),
        "overview": str(out / "tables" / "dataset_overview.csv"),
        "class_distribution": str(out / "figures" / "class_distribution.png"),
        "feature_relevance": str(out / "figures" / "feature_relevance_mutual_information.png"),
    }


def _class_label(value: object, class_names: list[str] | None) -> str:
    if class_names is not None:
        try:
            idx = int(value)
            if 0 <= idx < len(class_names):
                return str(class_names[idx])
        except (TypeError, ValueError):
            pass
    return str(value)


def _safe_name(value: object) -> str:
    text = str(value)
    safe = "".join(ch if ch.isalnum() or ch in {"-", "_"} else "_" for ch in text)
    while "__" in safe:
        safe = safe.replace("__", "_")
    return safe.strip("_")[:80] or "feature"


def _palette(n: int, cmap_name: str) -> list:
    if n <= 0:
        return []
    cmap = plt.get_cmap(cmap_name)
    if n == 1:
        return [cmap(0.55)]
    return [cmap(x) for x in np.linspace(0.15, 0.85, n)]


def _value_colors(values: np.ndarray, cmap_name: str, lower: float = 0.30, upper: float = 0.85) -> list:
    values = np.asarray(values, dtype=float)
    if values.size == 0:
        return []
    finite = values[np.isfinite(values)]
    if finite.size == 0 or float(np.nanmax(finite) - np.nanmin(finite)) == 0.0:
        return _palette(len(values), cmap_name)
    normed = (values - np.nanmin(finite)) / (np.nanmax(finite) - np.nanmin(finite))
    cmap = plt.get_cmap(cmap_name)
    return [cmap(lower + (upper - lower) * x) if np.isfinite(x) else cmap(lower) for x in normed]

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import Normalize, TwoSlopeNorm
from matplotlib.patches import Patch

from .io import ensure_dir


SEQUENTIAL_CMAP = "Blues"
SEQUENTIAL_CMAP_ALT = "YlGnBu"
DIVERGING_CMAP = "RdBu_r"
CATEGORICAL_CMAP = "tab20"
WARNING_CMAP = "Oranges"


_THEME = {
    "axes.edgecolor": "#303030",
    "axes.labelcolor": "#202020",
    "axes.titleweight": "semibold",
    "axes.titlesize": 13,
    "axes.labelsize": 11,
    "xtick.color": "#202020",
    "ytick.color": "#202020",
    "grid.color": "#D9D9D9",
    "grid.linewidth": 0.7,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
}


def apply_publication_style() -> None:
    plt.rcParams.update(_THEME)


def save_current_figure(path: str | Path, dpi: int = 300) -> Path:
    path = Path(path)
    ensure_dir(path.parent)
    plt.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close()
    return path


def _format_axis_label(value: object, max_len: int = 34) -> str:
    text = str(value)
    return text if len(text) <= max_len else text[: max_len - 1] + "…"


def _colors_from_cmap(n: int, cmap_name: str = CATEGORICAL_CMAP, lower: float = 0.15, upper: float = 0.85) -> list:
    cmap = plt.get_cmap(cmap_name)
    if n <= 0:
        return []
    if n == 1:
        return [cmap((lower + upper) / 2)]
    return [cmap(x) for x in np.linspace(lower, upper, n)]


def _value_colors(values: np.ndarray, cmap_name: str = SEQUENTIAL_CMAP, lower: float = 0.30, upper: float = 0.85) -> list:
    values = np.asarray(values, dtype=float)
    if values.size == 0:
        return []
    finite = values[np.isfinite(values)]
    if finite.size == 0 or float(np.nanmax(finite) - np.nanmin(finite)) == 0.0:
        return _colors_from_cmap(len(values), cmap_name, lower=0.45, upper=0.70)
    norm = Normalize(vmin=float(np.nanmin(finite)), vmax=float(np.nanmax(finite)))
    cmap = plt.get_cmap(cmap_name)
    return [cmap(lower + (upper - lower) * norm(v)) if np.isfinite(v) else cmap(lower) for v in values]


def _add_bar_labels(ax: plt.Axes, values: list[float] | np.ndarray, fmt: str = "{:.3g}") -> None:
    values = np.asarray(values, dtype=float)
    if values.size == 0:
        return
    finite = values[np.isfinite(values)]
    span = float(np.nanmax(finite)) if finite.size else 0.0
    offset = 0.01 * span if span > 0 else 0.02
    for patch, value in zip(ax.patches, values):
        if not np.isfinite(value):
            continue
        ax.text(
            patch.get_x() + patch.get_width() / 2,
            patch.get_height() + offset,
            fmt.format(value),
            ha="center",
            va="bottom",
            fontsize=8,
            rotation=0,
        )


def _text_panel(
    message: str,
    title: str | None = None,
    figsize: tuple[float, float] = (8.0, 3.8),
) -> plt.Figure:
    apply_publication_style()
    fig, ax = plt.subplots(figsize=figsize)
    ax.axis("off")
    if title:
        ax.set_title(title)
    ax.text(
        0.5,
        0.5,
        message,
        ha="center",
        va="center",
        wrap=True,
        fontsize=11,
        bbox={"boxstyle": "round,pad=0.6", "facecolor": "#F3F6FA", "edgecolor": "#B9C5D3"},
    )
    fig.tight_layout()
    return fig


def plot_confusion_matrix(
    cm: pd.DataFrame,
    title: str = "Confusion matrix",
    normalize: bool = False,
    figsize: tuple[float, float] | None = None,
    cmap: str = SEQUENTIAL_CMAP,
) -> plt.Figure:
    apply_publication_style()
    data = cm.astype(float)
    if normalize:
        data = data.div(data.sum(axis=1).replace(0, np.nan), axis=0).fillna(0)

    n_labels = max(len(data.index), len(data.columns), 1)
    if figsize is None:
        figsize = (max(6.2, 0.75 * n_labels + 3.0), max(5.0, 0.65 * n_labels + 2.4))

    fig, ax = plt.subplots(figsize=figsize)
    image = ax.imshow(data.values, aspect="auto", cmap=cmap, vmin=0)
    cbar = fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Share" if normalize else "Count")

    ax.set_title(title)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_xticks(np.arange(len(data.columns)))
    ax.set_yticks(np.arange(len(data.index)))
    ax.set_xticklabels([_format_axis_label(v, 22) for v in data.columns], rotation=45, ha="right")
    ax.set_yticklabels([_format_axis_label(v, 22) for v in data.index])

    if data.size <= 100:
        max_value = np.nanmax(data.values) if data.size else 0
        threshold = max_value / 2 if max_value > 0 else 0
        for i in range(data.shape[0]):
            for j in range(data.shape[1]):
                value = data.iloc[i, j]
                text = f"{value:.2f}" if normalize else f"{int(value)}"
                color = "white" if value > threshold else "#202020"
                ax.text(j, i, text, ha="center", va="center", fontsize=8, color=color)

    fig.tight_layout()
    return fig


def plot_client_class_heatmap(
    class_counts: pd.DataFrame,
    title: str = "Client class distribution",
    normalize: bool = False,
    figsize: tuple[float, float] | None = None,
    cmap: str = SEQUENTIAL_CMAP_ALT,
) -> plt.Figure:
    apply_publication_style()
    data = class_counts.astype(float)
    if normalize:
        data = data.div(data.sum(axis=1).replace(0, np.nan), axis=0).fillna(0)

    if figsize is None:
        figsize = (max(7.0, 0.7 * len(data.columns) + 3.0), max(4.2, 0.35 * len(data.index) + 2.2))

    fig, ax = plt.subplots(figsize=figsize)
    image = ax.imshow(data.values, aspect="auto", cmap=cmap, vmin=0)
    cbar = fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Class share" if normalize else "Sample count")
    ax.set_title(title)
    ax.set_xlabel("Class")
    ax.set_ylabel("Client")
    ax.set_xticks(np.arange(len(data.columns)))
    ax.set_yticks(np.arange(len(data.index)))
    ax.set_xticklabels([_format_axis_label(v, 24) for v in data.columns], rotation=45, ha="right")
    ax.set_yticklabels(data.index)

    if data.size <= 120:
        max_value = np.nanmax(data.values) if data.size else 0
        threshold = max_value / 2 if max_value > 0 else 0
        for i in range(data.shape[0]):
            for j in range(data.shape[1]):
                value = data.iloc[i, j]
                if normalize:
                    text = f"{value:.1%}" if value > 0 else ""
                else:
                    text = f"{int(value)}" if value > 0 else ""
                color = "white" if value > threshold else "#202020"
                ax.text(j, i, text, ha="center", va="center", fontsize=7, color=color)

    fig.tight_layout()
    return fig


def plot_metric_by_parameter(
    results: pd.DataFrame,
    parameter_col: str,
    metric_col: str,
    title: str | None = None,
    figsize: tuple[float, float] = (7.0, 4.5),
) -> plt.Figure:
    apply_publication_style()
    data = results.sort_values(parameter_col)
    fig, ax = plt.subplots(figsize=figsize)
    ax.plot(data[parameter_col].astype(str), data[metric_col], marker="o", linewidth=2.0, color="#1F77B4")
    ax.scatter(data[parameter_col].astype(str), data[metric_col], s=48, color="#0B3C5D", zorder=3)
    ax.set_xlabel(parameter_col)
    ax.set_ylabel(metric_col)
    ax.set_title(title or f"{metric_col} by {parameter_col}")
    ax.tick_params(axis="x", rotation=45)
    ax.grid(True, alpha=0.35)
    fig.tight_layout()
    return fig


def plot_tuning_heatmap(
    results: pd.DataFrame,
    x_col: str,
    y_col: str,
    metric_col: str,
    title: str | None = None,
    figsize: tuple[float, float] = (7.0, 5.0),
    cmap: str = SEQUENTIAL_CMAP,
) -> plt.Figure:
    apply_publication_style()
    pivot = results.pivot_table(index=y_col, columns=x_col, values=metric_col, aggfunc="mean")
    fig, ax = plt.subplots(figsize=figsize)
    image = ax.imshow(pivot.values, aspect="auto", cmap=cmap)
    cbar = fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label(metric_col)
    ax.set_xlabel(x_col)
    ax.set_ylabel(y_col)
    ax.set_title(title or f"{metric_col} tuning heatmap")
    ax.set_xticks(np.arange(len(pivot.columns)))
    ax.set_yticks(np.arange(len(pivot.index)))
    ax.set_xticklabels(pivot.columns, rotation=45, ha="right")
    ax.set_yticklabels(pivot.index)

    if pivot.size <= 100:
        max_value = np.nanmax(pivot.values) if pivot.size else 0
        min_value = np.nanmin(pivot.values) if pivot.size else 0
        threshold = min_value + 0.6 * (max_value - min_value)
        for i in range(pivot.shape[0]):
            for j in range(pivot.shape[1]):
                value = pivot.iloc[i, j]
                if pd.notna(value):
                    color = "white" if value > threshold else "#202020"
                    ax.text(j, i, f"{value:.3f}", ha="center", va="center", fontsize=7, color=color)

    fig.tight_layout()
    return fig


def plot_per_class_metric(
    classification_report: pd.DataFrame,
    metric_col: str = "f1-score",
    title: str | None = None,
    figsize: tuple[float, float] | None = None,
) -> plt.Figure:
    apply_publication_style()
    excluded = {"accuracy", "macro avg", "weighted avg"}
    data = classification_report[~classification_report["label"].isin(excluded)].copy()
    data = data[pd.to_numeric(data[metric_col], errors="coerce").notna()]
    data[metric_col] = data[metric_col].astype(float)
    data = data.sort_values(metric_col, ascending=True)

    if figsize is None:
        figsize = (max(7.2, 0.45 * len(data) + 4.5), 4.8)

    fig, ax = plt.subplots(figsize=figsize)
    values = data[metric_col].to_numpy(dtype=float)
    colors = _value_colors(values, cmap_name="Greens", lower=0.35, upper=0.85)
    ax.bar(data["label"].astype(str), values, color=colors, edgecolor="#303030", linewidth=0.4)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("Class")
    ax.set_ylabel(metric_col)
    ax.set_title(title or f"Per-class {metric_col}")
    ax.tick_params(axis="x", rotation=45)
    ax.grid(axis="y", alpha=0.30)
    _add_bar_labels(ax, values, fmt="{:.2f}")
    fig.tight_layout()
    return fig


def plot_binning_score_curves(
    aggregated_scores: pd.DataFrame,
    feature: str,
    title: str | None = None,
    figsize: tuple[float, float] = (7.0, 4.5),
) -> plt.Figure:
    apply_publication_style()
    data = aggregated_scores[aggregated_scores["feature"] == feature].sort_values("width")
    if data.empty:
        return _text_panel(f"No binning-score entries for feature: {feature}", title or "Binning score curve", figsize)

    fig, ax = plt.subplots(figsize=figsize)
    ax.plot(data["width"], data["score_mean"], marker="o", linewidth=2.0, color="#1F77B4")
    if "score_std" in data.columns:
        lower = data["score_mean"] - data["score_std"].fillna(0)
        upper = data["score_mean"] + data["score_std"].fillna(0)
        ax.fill_between(data["width"], lower, upper, alpha=0.18, color="#1F77B4")
    best_idx = data["score_mean"].astype(float).idxmax()
    best = data.loc[best_idx]
    ax.scatter([best["width"]], [best["score_mean"]], s=80, color="#D62728", zorder=4, label="best score")
    ax.axvline(best["width"], color="#D62728", linestyle="--", linewidth=1.0, alpha=0.7)
    ax.set_xscale("log")
    ax.set_xlabel("Bin width")
    ax.set_ylabel("Aggregated binning score")
    ax.set_title(title or f"Binning score curve — {feature}")
    ax.grid(True, alpha=0.30)
    ax.legend(frameon=False)
    fig.tight_layout()
    return fig


def plot_dirsign_convergence(
    history: pd.DataFrame,
    title: str = "DirSign convergence",
    figsize: tuple[float, float] = (7.0, 4.5),
) -> plt.Figure:
    apply_publication_style()
    if history.empty:
        return _text_panel("No DirSign history was recorded.", title, figsize)

    fig, ax = plt.subplots(figsize=figsize)
    ax.plot(history["round"], history["max_abs_update"], marker="o", linewidth=2.0, color="#D62728", label="max_abs_update")
    ax.plot(history["round"], history["mean_abs_update"], marker="s", linewidth=2.0, color="#1F77B4", label="mean_abs_update")
    ax.set_xlabel("Round")
    ax.set_ylabel("Update magnitude")
    ax.set_title(title)
    ax.grid(True, alpha=0.30)
    ax.legend(frameon=False)
    fig.tight_layout()
    return fig


def plot_hash_collision_summary(
    collision_summary: pd.DataFrame,
    title: str = "Hash collision summary",
    figsize: tuple[float, float] = (8.0, 4.8),
) -> plt.Figure:
    apply_publication_style()
    required = {"feature", "estimated_collisions"}
    if collision_summary.empty or not required.issubset(collision_summary.columns):
        return _text_panel("No hash-collision summary is available.", title, figsize)

    data = collision_summary.copy()
    data["estimated_collisions"] = pd.to_numeric(data["estimated_collisions"], errors="coerce").fillna(0.0)
    data = data.sort_values("estimated_collisions", ascending=False)

    if float(data["estimated_collisions"].max()) <= 0.0:
        feature_count = len(data)
        hash_space = "unknown"
        if "hash_space" in data.columns and data["hash_space"].notna().any():
            hash_space = str(data["hash_space"].dropna().iloc[0])
        return _text_panel(
            f"No estimated hash collisions were detected.\nFeatures checked: {feature_count}\nHash space: {hash_space}",
            title,
            figsize,
        )

    fig, ax = plt.subplots(figsize=figsize)
    labels = [_format_axis_label(v, 26) for v in data["feature"]]
    values = data["estimated_collisions"].astype(float).to_numpy()
    ax.bar(labels, values, color=_value_colors(values, cmap_name=WARNING_CMAP, lower=0.35, upper=0.85), edgecolor="#303030", linewidth=0.4)
    ax.set_xlabel("Feature")
    ax.set_ylabel("Estimated collisions")
    ax.set_title(title)
    ax.tick_params(axis="x", rotation=45)
    ax.grid(axis="y", alpha=0.30)
    _add_bar_labels(ax, values, fmt="{:.1f}")
    fig.tight_layout()
    return fig


def plot_hash_collision_rate(
    collision_summary: pd.DataFrame,
    title: str = "Hash collision rate by feature",
    figsize: tuple[float, float] = (8.0, 4.8),
) -> plt.Figure:
    apply_publication_style()
    required = {"feature", "collision_rate"}
    if collision_summary.empty or not required.issubset(collision_summary.columns):
        return _text_panel("No hash-collision-rate summary is available.", title, figsize)

    data = collision_summary.copy()
    data["collision_rate"] = pd.to_numeric(data["collision_rate"], errors="coerce").fillna(0.0)
    data = data.sort_values("collision_rate", ascending=False)

    if float(data["collision_rate"].max()) <= 0.0:
        return _text_panel("All estimated collision rates are zero under the current hash dimension.", title, figsize)

    fig, ax = plt.subplots(figsize=figsize)
    labels = [_format_axis_label(v, 26) for v in data["feature"]]
    values = data["collision_rate"].astype(float).to_numpy()
    ax.bar(labels, values, color=_value_colors(values, cmap_name=WARNING_CMAP, lower=0.35, upper=0.85), edgecolor="#303030", linewidth=0.4)
    ax.set_xlabel("Feature")
    ax.set_ylabel("Collision rate")
    ax.set_title(title)
    ax.tick_params(axis="x", rotation=45)
    ax.grid(axis="y", alpha=0.30)
    _add_bar_labels(ax, values, fmt="{:.2%}")
    fig.tight_layout()
    return fig


def plot_correlation_heatmap_from_matrix(
    corr: pd.DataFrame,
    title: str = "Correlation heatmap",
    figsize: tuple[float, float] | None = None,
    annotate: bool | None = None,
) -> plt.Figure:
    apply_publication_style()
    if corr.empty or corr.shape[0] < 2:
        return _text_panel("Not enough features for a correlation heatmap.", title)

    labels = list(corr.columns)
    if figsize is None:
        figsize = (max(7.6, 0.48 * len(labels) + 4.2), max(6.0, 0.42 * len(labels) + 3.2))
    if annotate is None:
        annotate = len(labels) <= 14

    fig, ax = plt.subplots(figsize=figsize)
    norm = TwoSlopeNorm(vmin=-1.0, vcenter=0.0, vmax=1.0)
    image = ax.imshow(corr.values, cmap=DIVERGING_CMAP, norm=norm, aspect="auto")
    cbar = fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Pearson correlation")
    ax.set_title(title)
    ax.set_xticks(np.arange(len(labels)))
    ax.set_yticks(np.arange(len(labels)))
    ax.set_xticklabels([_format_axis_label(c, 28) for c in labels], rotation=60, ha="right")
    ax.set_yticklabels([_format_axis_label(c, 32) for c in labels])

    if annotate:
        for i in range(len(labels)):
            for j in range(len(labels)):
                value = corr.iloc[i, j]
                color = "white" if abs(value) > 0.55 else "#202020"
                ax.text(j, i, f"{value:.2f}", ha="center", va="center", fontsize=7, color=color)

    fig.tight_layout()
    return fig


def plot_local_model_metric_spread(
    client_metrics: pd.DataFrame,
    metric_col: str = "macro_f1",
    title: str | None = None,
    figsize: tuple[float, float] | None = None,
) -> plt.Figure:
    apply_publication_style()
    required = {"client_id", metric_col}
    if client_metrics.empty or not required.issubset(client_metrics.columns):
        return _text_panel(f"No local-client metric data available for {metric_col}.", title or "Local model metric spread")

    data = client_metrics.copy()
    data[metric_col] = pd.to_numeric(data[metric_col], errors="coerce")
    data = data.dropna(subset=[metric_col]).sort_values(metric_col, ascending=True)
    if figsize is None:
        figsize = (max(7.2, 0.42 * len(data) + 3.8), 4.8)

    values = data[metric_col].to_numpy(dtype=float)
    labels = [f"C{int(v)}" for v in data["client_id"]]
    fig, ax = plt.subplots(figsize=figsize)
    ax.bar(labels, values, color=_value_colors(values, cmap_name="Purples", lower=0.35, upper=0.85), edgecolor="#303030", linewidth=0.4)
    mean_value = float(np.nanmean(values)) if len(values) else np.nan
    if np.isfinite(mean_value):
        ax.axhline(mean_value, linestyle="--", linewidth=1.4, color="#D62728", label=f"mean = {mean_value:.3f}")
        ax.legend(frameon=False)
    ax.set_ylim(0, 1.05 if np.nanmax(values) <= 1.0 else np.nanmax(values) * 1.10)
    ax.set_xlabel("Client model")
    ax.set_ylabel(metric_col)
    ax.set_title(title or f"Local-only client model spread — {metric_col}")
    ax.grid(axis="y", alpha=0.30)
    _add_bar_labels(ax, values, fmt="{:.2f}")
    fig.tight_layout()
    return fig


def plot_local_model_metric_boxplot(
    client_metrics: pd.DataFrame,
    metric_cols: list[str] | None = None,
    title: str = "Local-only metric distribution",
    figsize: tuple[float, float] = (8.2, 4.8),
) -> plt.Figure:
    apply_publication_style()
    metric_cols = metric_cols or ["accuracy", "balanced_accuracy", "macro_f1", "weighted_f1"]
    available = [col for col in metric_cols if col in client_metrics.columns]
    if client_metrics.empty or not available:
        return _text_panel("No local-client metric columns are available.", title, figsize)

    data = [pd.to_numeric(client_metrics[col], errors="coerce").dropna().to_numpy(dtype=float) for col in available]
    fig, ax = plt.subplots(figsize=figsize)
    box = ax.boxplot(data, labels=available, patch_artist=True, showmeans=True)
    colors = _colors_from_cmap(len(available), cmap_name=CATEGORICAL_CMAP, lower=0.12, upper=0.78)
    for patch, color in zip(box["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.72)
        patch.set_edgecolor("#303030")
    for median in box["medians"]:
        median.set_color("#202020")
        median.set_linewidth(1.4)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Metric value")
    ax.set_title(title)
    ax.tick_params(axis="x", rotation=25)
    ax.grid(axis="y", alpha=0.30)
    fig.tight_layout()
    return fig

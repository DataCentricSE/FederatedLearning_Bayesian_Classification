from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .io import ensure_dir, save_dataframe, save_json
from .plotting import apply_publication_style, save_current_figure


CORE_METRICS = [
    "accuracy",
    "balanced_accuracy",
    "macro_precision",
    "macro_recall",
    "macro_f1",
    "weighted_f1",
    "mcc",
]


@dataclass(frozen=True)
class MethodProfile:
    key: str
    display_name: str
    output_dir: str
    family: str
    information_exposure_rank: int
    information_exposure_label: str
    plotting_order: int
    description: str


METHOD_PROFILES: dict[str, MethodProfile] = {

    "local_only": MethodProfile(
        key="local_only",
        display_name="Local-only NB",
        output_dir="local_only",
        family="no_collaboration_baseline",
        information_exposure_rank=0,
        information_exposure_label="no server-side model aggregation",
        plotting_order=5,
        description="No-aggregation baseline: each client trains and evaluates its own CategoricalNB model under the same FL-compatible preprocessing layer.",
    ),
    "central_mdlp": MethodProfile(
        key="central_mdlp",
        display_name="Central MDLP/tree NB",
        output_dir="central_mdlp",
        family="centralized_reference",
        information_exposure_rank=4,
        information_exposure_label="centralized raw-data baseline",
        plotting_order=10,
        description="Centralized supervised tree-discretized CategoricalNB reference baseline.",
    ),
    "central_same_preprocessing": MethodProfile(
        key="central_same_preprocessing",
        display_name="Central same preprocessing NB",
        output_dir="central_same_preprocessing",
        family="centralized_control",
        information_exposure_rank=4,
        information_exposure_label="centralized raw-data baseline",
        plotting_order=20,
        description="Centralized CategoricalNB using the FL-compatible score-based binning and SHA-256 hashing preprocessing.",
    ),
    "fl_counting": MethodProfile(
        key="fl_counting",
        display_name="FL counting NB",
        output_dir="fl_counting",
        family="federated_upper_bound",
        information_exposure_rank=3,
        information_exposure_label="local sufficient statistics",
        plotting_order=30,
        description="Federated utility upper-bound that aggregates local Naive Bayes count tables.",
    ),
    "fl_dirsign": MethodProfile(
        key="fl_dirsign",
        display_name="FL DirSign NB",
        output_dir="fl_dirsign",
        family="proposed",
        information_exposure_rank=1,
        information_exposure_label="normalized PMF correction directions",
        plotting_order=40,
        description="Proposed direction-based PMF aggregation after score-based federated binning and SHA-256 hashing.",
    ),
}


@dataclass(frozen=True)
class ComparisonResult:
    combined_metrics: pd.DataFrame
    publication_table: pd.DataFrame
    aggregate_summary: pd.DataFrame
    rankings: pd.DataFrame
    deltas: pd.DataFrame
    availability: pd.DataFrame


def selected_profiles(methods: Iterable[str] | None = None) -> list[MethodProfile]:
    if methods is None:
        return sorted(METHOD_PROFILES.values(), key=lambda p: p.plotting_order)
    out = []
    for method in methods:
        if method not in METHOD_PROFILES:
            raise ValueError(f"Unknown method '{method}'. Available: {sorted(METHOD_PROFILES)}")
        out.append(METHOD_PROFILES[method])
    return sorted(out, key=lambda p: p.plotting_order)


def discover_final_metric_files(
    results_root: str | Path,
    methods: Iterable[str] | None = None,
    datasets: Iterable[str] | None = None,
) -> tuple[list[dict], pd.DataFrame]:
    root = Path(results_root)
    dataset_filter = set(datasets) if datasets is not None else None
    rows: list[dict] = []
    availability_rows: list[dict] = []

    for profile in selected_profiles(methods):
        method_dir = root / profile.output_dir
        if not method_dir.exists():
            availability_rows.append(
                {
                    "method": profile.key,
                    "method_display": profile.display_name,
                    "dataset": "*",
                    "status": "missing_method_directory",
                    "path": str(method_dir),
                }
            )
            continue

        candidate_datasets = sorted([p.name for p in method_dir.iterdir() if p.is_dir()])
        if dataset_filter is not None:
            candidate_datasets = [d for d in candidate_datasets if d in dataset_filter]

        if not candidate_datasets:
            availability_rows.append(
                {
                    "method": profile.key,
                    "method_display": profile.display_name,
                    "dataset": "*" if dataset_filter is None else ",".join(sorted(dataset_filter)),
                    "status": "no_dataset_directories",
                    "path": str(method_dir),
                }
            )
            continue

        for dataset in candidate_datasets:
            path = method_dir / dataset / "tables" / "final_metrics.csv"
            status = "available" if path.exists() else "missing_final_metrics"
            availability_rows.append(
                {
                    "method": profile.key,
                    "method_display": profile.display_name,
                    "dataset": dataset,
                    "status": status,
                    "path": str(path),
                }
            )
            if path.exists():
                rows.append({"profile": profile, "dataset": dataset, "path": path})

    return rows, pd.DataFrame(availability_rows)


def load_final_metrics(
    results_root: str | Path = "outputs",
    methods: Iterable[str] | None = None,
    datasets: Iterable[str] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    metric_files, availability = discover_final_metric_files(results_root, methods=methods, datasets=datasets)
    frames: list[pd.DataFrame] = []
    for item in metric_files:
        profile: MethodProfile = item["profile"]
        frame = pd.read_csv(item["path"])
        if frame.empty:
            continue
        frame = frame.copy()
        frame["method"] = profile.key
        frame["method_display"] = profile.display_name
        frame["method_family"] = profile.family
        frame["method_order"] = profile.plotting_order
        frame["information_exposure_rank"] = profile.information_exposure_rank
        frame["information_exposure_label"] = profile.information_exposure_label
        frame["result_file"] = str(item["path"])
        if "dataset" not in frame.columns:
            frame["dataset"] = item["dataset"]
        frames.append(frame)

    if not frames:
        return pd.DataFrame(), availability

    combined = pd.concat(frames, ignore_index=True)
    combined = combined.sort_values(["dataset", "method_order"]).reset_index(drop=True)
    return combined, availability


def make_publication_table(metrics: pd.DataFrame, decimals: int = 3) -> pd.DataFrame:
    if metrics.empty:
        return pd.DataFrame()
    keep = ["dataset", "method_display", *[m for m in CORE_METRICS if m in metrics.columns]]
    out = metrics[keep].copy()
    for col in CORE_METRICS:
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce").round(decimals)
    return out.rename(columns={"method_display": "method"})


def make_metric_pivots(metrics: pd.DataFrame, metric_cols: Iterable[str] = CORE_METRICS) -> dict[str, pd.DataFrame]:
    pivots: dict[str, pd.DataFrame] = {}
    if metrics.empty:
        return pivots
    for metric in metric_cols:
        if metric not in metrics.columns:
            continue
        pivot = metrics.pivot_table(index="dataset", columns="method_display", values=metric, aggfunc="mean")
        pivots[metric] = pivot.reset_index()
    return pivots


def make_aggregate_summary(metrics: pd.DataFrame, metric_cols: Iterable[str] = CORE_METRICS) -> pd.DataFrame:
    if metrics.empty:
        return pd.DataFrame()
    numeric_metrics = [m for m in metric_cols if m in metrics.columns]
    if not numeric_metrics:
        return pd.DataFrame()
    grouped = metrics.groupby(["method", "method_display", "method_family", "method_order"], as_index=False)[numeric_metrics].agg(["mean", "std", "min", "max"])
    grouped.columns = ["_".join([str(v) for v in col if str(v)]) for col in grouped.columns]
    grouped = grouped.rename(
        columns={
            "method_": "method",
            "method_display_": "method_display",
            "method_family_": "method_family",
            "method_order_": "method_order",
        }
    )
    return grouped.sort_values("method_order").reset_index(drop=True)


def make_rankings(metrics: pd.DataFrame, metric_col: str = "macro_f1") -> pd.DataFrame:
    if metrics.empty or metric_col not in metrics.columns:
        return pd.DataFrame()
    out = metrics[["dataset", "method", "method_display", metric_col]].copy()
    out[metric_col] = pd.to_numeric(out[metric_col], errors="coerce")
    out["rank"] = out.groupby("dataset")[metric_col].rank(method="min", ascending=False)
    return out.sort_values(["dataset", "rank", "method_display"]).reset_index(drop=True)


def make_deltas(
    metrics: pd.DataFrame,
    baseline_method: str = "central_same_preprocessing",
    metric_cols: Iterable[str] = CORE_METRICS,
) -> pd.DataFrame:
    if metrics.empty:
        return pd.DataFrame()
    baseline = metrics[metrics["method"] == baseline_method]
    if baseline.empty:
        return pd.DataFrame()
    cols = [m for m in metric_cols if m in metrics.columns]
    base = baseline[["dataset", *cols]].copy().set_index("dataset")
    rows = []
    for _, row in metrics.iterrows():
        dataset = row["dataset"]
        if dataset not in base.index:
            continue
        new_row = {
            "dataset": dataset,
            "method": row["method"],
            "method_display": row["method_display"],
            "baseline_method": baseline_method,
        }
        for metric in cols:
            new_row[f"delta_{metric}"] = pd.to_numeric(row[metric], errors="coerce") - pd.to_numeric(base.loc[dataset, metric], errors="coerce")
        rows.append(new_row)
    return pd.DataFrame(rows)


def build_comparison(
    results_root: str | Path = "outputs",
    methods: Iterable[str] | None = None,
    datasets: Iterable[str] | None = None,
    primary_metric: str = "macro_f1",
) -> ComparisonResult:
    combined, availability = load_final_metrics(results_root, methods=methods, datasets=datasets)
    publication_table = make_publication_table(combined)
    aggregate_summary = make_aggregate_summary(combined)
    rankings = make_rankings(combined, metric_col=primary_metric)
    deltas = make_deltas(combined, baseline_method="central_same_preprocessing")
    return ComparisonResult(
        combined_metrics=combined,
        publication_table=publication_table,
        aggregate_summary=aggregate_summary,
        rankings=rankings,
        deltas=deltas,
        availability=availability,
    )


def save_comparison_tables(result: ComparisonResult, output_dir: str | Path) -> None:
    out = Path(output_dir)
    tables = ensure_dir(out / "tables")
    save_dataframe(result.combined_metrics, tables / "combined_final_metrics.csv")
    save_dataframe(result.publication_table, tables / "publication_metrics_table.csv")
    save_dataframe(result.aggregate_summary, tables / "aggregate_summary_by_method.csv")
    save_dataframe(result.rankings, tables / "method_rankings.csv")
    save_dataframe(result.deltas, tables / "delta_vs_central_same_preprocessing.csv")
    save_dataframe(result.availability, tables / "result_availability.csv")

    pivots = make_metric_pivots(result.combined_metrics)
    for metric, pivot in pivots.items():
        save_dataframe(pivot, tables / f"pivot_{metric}.csv")

    latex_path = tables / "publication_metrics_table.tex"
    if not result.publication_table.empty:
        latex_path.write_text(result.publication_table.to_latex(index=False, escape=True), encoding="utf-8")

    method_profiles = pd.DataFrame([profile.__dict__ for profile in selected_profiles()])
    save_dataframe(method_profiles, tables / "method_profiles.csv")


def _method_colors(methods: list[str]) -> dict[str, object]:
    cmap = plt.get_cmap("Set2")
    return {method: cmap(i % cmap.N) for i, method in enumerate(methods)}


def plot_metric_comparison(
    metrics: pd.DataFrame,
    metric_col: str,
    title: str | None = None,
    figsize: tuple[float, float] | None = None,
) -> plt.Figure:
    apply_publication_style()
    if metrics.empty or metric_col not in metrics.columns:
        fig, ax = plt.subplots(figsize=(7.2, 3.8))
        ax.axis("off")
        ax.text(0.5, 0.5, f"No data available for {metric_col}.", ha="center", va="center")
        return fig

    data = metrics.copy().sort_values(["dataset", "method_order"])
    datasets = data["dataset"].drop_duplicates().tolist()
    methods = data.sort_values("method_order")["method_display"].drop_duplicates().tolist()
    values = data.pivot_table(index="dataset", columns="method_display", values=metric_col, aggfunc="mean").reindex(index=datasets, columns=methods)

    if figsize is None:
        figsize = (max(8.0, 1.15 * len(datasets) + 3.5), 5.0)
    fig, ax = plt.subplots(figsize=figsize)
    x = np.arange(len(datasets))
    width = min(0.18, 0.78 / max(len(methods), 1))
    colors = _method_colors(methods)

    for idx, method in enumerate(methods):
        offset = (idx - (len(methods) - 1) / 2) * width
        y = values[method].to_numpy(dtype=float)
        bars = ax.bar(x + offset, y, width=width, label=method, color=colors[method], edgecolor="#303030", linewidth=0.35)
        for bar, value in zip(bars, y):
            if np.isfinite(value):
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.012, f"{value:.2f}", ha="center", va="bottom", fontsize=7, rotation=90)

    ax.set_ylabel(metric_col.replace("_", " "))
    ax.set_xlabel("Dataset")
    ax.set_title(title or f"Method comparison — {metric_col}")
    ax.set_xticks(x)
    ax.set_xticklabels(datasets, rotation=35, ha="right")
    if metric_col in {"accuracy", "balanced_accuracy", "macro_precision", "macro_recall", "macro_f1", "weighted_f1"}:
        ax.set_ylim(0, 1.08)
    ax.grid(axis="y", alpha=0.30)
    ax.legend(frameon=False, ncols=2, fontsize=8)
    fig.tight_layout()
    return fig


def plot_metric_heatmap(
    metrics: pd.DataFrame,
    metric_col: str,
    title: str | None = None,
    figsize: tuple[float, float] | None = None,
) -> plt.Figure:
    apply_publication_style()
    if metrics.empty or metric_col not in metrics.columns:
        fig, ax = plt.subplots(figsize=(7.2, 3.8))
        ax.axis("off")
        ax.text(0.5, 0.5, f"No data available for {metric_col}.", ha="center", va="center")
        return fig

    ordered = metrics.sort_values(["dataset", "method_order"])
    datasets = ordered["dataset"].drop_duplicates().tolist()
    methods = ordered.sort_values("method_order")["method_display"].drop_duplicates().tolist()
    pivot = ordered.pivot_table(index="dataset", columns="method_display", values=metric_col, aggfunc="mean").reindex(index=datasets, columns=methods)

    if figsize is None:
        figsize = (max(7.2, 0.72 * len(methods) + 3.5), max(4.8, 0.55 * len(datasets) + 2.5))
    fig, ax = plt.subplots(figsize=figsize)
    data = pivot.to_numpy(dtype=float)
    image = ax.imshow(data, cmap="YlGnBu", vmin=0 if np.nanmin(data) >= 0 else None, vmax=1 if np.nanmax(data) <= 1 else None, aspect="auto")
    cbar = fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label(metric_col.replace("_", " "))
    ax.set_title(title or f"Method-dataset heatmap — {metric_col}")
    ax.set_xlabel("Method")
    ax.set_ylabel("Dataset")
    ax.set_xticks(np.arange(len(methods)))
    ax.set_yticks(np.arange(len(datasets)))
    ax.set_xticklabels(methods, rotation=45, ha="right")
    ax.set_yticklabels(datasets)

    if pivot.size <= 80:
        finite = data[np.isfinite(data)]
        threshold = float(np.nanmin(finite) + 0.62 * (np.nanmax(finite) - np.nanmin(finite))) if finite.size else 0.5
        for i in range(data.shape[0]):
            for j in range(data.shape[1]):
                value = data[i, j]
                if np.isfinite(value):
                    color = "white" if value > threshold else "#202020"
                    ax.text(j, i, f"{value:.3f}", ha="center", va="center", fontsize=7, color=color)

    fig.tight_layout()
    return fig


def plot_delta_heatmap(
    deltas: pd.DataFrame,
    delta_col: str = "delta_macro_f1",
    title: str | None = None,
    figsize: tuple[float, float] | None = None,
) -> plt.Figure:
    apply_publication_style()
    if deltas.empty or delta_col not in deltas.columns:
        fig, ax = plt.subplots(figsize=(7.2, 3.8))
        ax.axis("off")
        ax.text(0.5, 0.5, f"No delta data available for {delta_col}.", ha="center", va="center")
        return fig

    data_frame = deltas.copy()
    pivot = data_frame.pivot_table(index="dataset", columns="method_display", values=delta_col, aggfunc="mean")
    if figsize is None:
        figsize = (max(7.2, 0.70 * len(pivot.columns) + 3.5), max(4.8, 0.55 * len(pivot.index) + 2.5))
    fig, ax = plt.subplots(figsize=figsize)
    data = pivot.to_numpy(dtype=float)
    max_abs = float(np.nanmax(np.abs(data))) if np.isfinite(data).any() else 1.0
    max_abs = max(max_abs, 1e-6)
    image = ax.imshow(data, cmap="RdBu_r", vmin=-max_abs, vmax=max_abs, aspect="auto")
    cbar = fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label(delta_col.replace("_", " "))
    ax.set_title(title or f"Delta vs central same preprocessing — {delta_col}")
    ax.set_xlabel("Method")
    ax.set_ylabel("Dataset")
    ax.set_xticks(np.arange(len(pivot.columns)))
    ax.set_yticks(np.arange(len(pivot.index)))
    ax.set_xticklabels(pivot.columns, rotation=45, ha="right")
    ax.set_yticklabels(pivot.index)

    if pivot.size <= 80:
        for i in range(data.shape[0]):
            for j in range(data.shape[1]):
                value = data[i, j]
                if np.isfinite(value):
                    color = "white" if abs(value) > 0.5 * max_abs else "#202020"
                    ax.text(j, i, f"{value:+.3f}", ha="center", va="center", fontsize=7, color=color)
    fig.tight_layout()
    return fig


def plot_exposure_utility(
    metrics: pd.DataFrame,
    metric_col: str = "macro_f1",
    title: str | None = None,
    figsize: tuple[float, float] = (7.2, 4.8),
) -> plt.Figure:
    apply_publication_style()
    if metrics.empty or metric_col not in metrics.columns:
        fig, ax = plt.subplots(figsize=figsize)
        ax.axis("off")
        ax.text(0.5, 0.5, f"No data available for {metric_col}.", ha="center", va="center")
        return fig

    data = metrics.copy()
    data[metric_col] = pd.to_numeric(data[metric_col], errors="coerce")
    summary = data.groupby(
        ["method_display", "information_exposure_rank", "information_exposure_label", "method_order"],
        as_index=False,
    )[metric_col].mean().sort_values("method_order")

    fig, ax = plt.subplots(figsize=figsize)
    colors = _method_colors(summary["method_display"].tolist())
    for _, row in summary.iterrows():
        ax.scatter(
            row["information_exposure_rank"],
            row[metric_col],
            s=110,
            color=colors[row["method_display"]],
            edgecolor="#303030",
            linewidth=0.6,
            label=row["method_display"],
        )
        ax.text(row["information_exposure_rank"] + 0.035, row[metric_col], row["method_display"], fontsize=8, va="center")

    ax.set_xlabel("Information exposure rank (lower is less informative communication)")
    ax.set_ylabel(f"Mean {metric_col.replace('_', ' ')}")
    ax.set_title(title or f"Utility vs information exposure — {metric_col}")
    ax.set_xticks([1, 2, 3, 4])
    ax.set_xlim(0.6, 4.7)
    if metric_col != "mcc":
        ax.set_ylim(0, 1.05)
    ax.grid(True, alpha=0.30)
    fig.tight_layout()
    return fig


def save_comparison_figures(
    result: ComparisonResult,
    output_dir: str | Path,
    metrics_to_plot: Iterable[str] = ("accuracy", "balanced_accuracy", "macro_f1", "weighted_f1"),
) -> None:
    figures = ensure_dir(Path(output_dir) / "figures")
    for metric in metrics_to_plot:
        if metric not in result.combined_metrics.columns:
            continue
        plot_metric_comparison(result.combined_metrics, metric, title=f"Method comparison — {metric}")
        save_current_figure(figures / f"method_comparison_{metric}.png")
        plot_metric_heatmap(result.combined_metrics, metric, title=f"Dataset-method heatmap — {metric}")
        save_current_figure(figures / f"method_heatmap_{metric}.png")
    if not result.deltas.empty:
        for metric in metrics_to_plot:
            delta_col = f"delta_{metric}"
            if delta_col in result.deltas.columns:
                plot_delta_heatmap(result.deltas, delta_col=delta_col)
                save_current_figure(figures / f"delta_vs_central_same_preprocessing_{metric}.png")
    if "macro_f1" in result.combined_metrics.columns:
        plot_exposure_utility(result.combined_metrics, "macro_f1")
        save_current_figure(figures / "utility_vs_information_exposure_macro_f1.png")


def save_comparison_run(
    result: ComparisonResult,
    output_dir: str | Path,
    params: dict,
    metrics_to_plot: Iterable[str] = ("accuracy", "balanced_accuracy", "macro_f1", "weighted_f1"),
) -> None:
    output = Path(output_dir)
    ensure_dir(output)
    save_comparison_tables(result, output)
    save_comparison_figures(result, output, metrics_to_plot=metrics_to_plot)
    save_json(params, output / "params" / "comparison_params.json")

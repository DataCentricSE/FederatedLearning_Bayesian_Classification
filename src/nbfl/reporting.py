from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .evaluation import EvaluationResult
from .io import make_run_dir, save_dataframe, save_json
from .plotting import plot_confusion_matrix, save_current_figure


@dataclass(frozen=True)
class SavedRunArtifacts:
    run_dir: Path
    metrics_path: Path
    report_path: Path
    confusion_matrix_path: Path
    params_path: Path
    confusion_figure_path: Path | None


def save_evaluation_run(
    result: EvaluationResult,
    root_dir: str | Path,
    dataset_name: str,
    experiment_name: str,
    params: dict[str, Any],
    seed: int | None = None,
    save_figure: bool = True,
    dpi: int = 300,
) -> SavedRunArtifacts:
    run_dir = make_run_dir(root_dir, dataset_name, experiment_name, seed)
    metrics_path = save_dataframe(result.metrics, run_dir / "tables" / "metrics.csv")
    report_path = save_dataframe(result.classification_report, run_dir / "tables" / "classification_report.csv")
    cm_path = save_dataframe(result.confusion_matrix, run_dir / "tables" / "confusion_matrix.csv", index=True)
    params_path = save_json(params, run_dir / "params" / "run_params.json")

    fig_path = None
    if save_figure:
        plot_confusion_matrix(result.confusion_matrix, title=f"{experiment_name} - confusion matrix")
        fig_path = save_current_figure(run_dir / "figures" / "confusion_matrix.png", dpi=dpi)

    return SavedRunArtifacts(run_dir, metrics_path, report_path, cm_path, params_path, fig_path)

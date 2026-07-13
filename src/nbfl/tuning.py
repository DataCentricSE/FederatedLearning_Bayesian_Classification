from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from typing import Any, Callable, Iterable

import pandas as pd


@dataclass(frozen=True)
class TuningResult:
    all_results: pd.DataFrame
    best_result: pd.Series | None
    best_params: dict[str, Any]


def parameter_grid(search_space: dict[str, Iterable[Any]]) -> list[dict[str, Any]]:
    keys = list(search_space.keys())
    values = [list(search_space[key]) for key in keys]
    return [dict(zip(keys, combo)) for combo in product(*values)]


def run_grid_search(
    runner: Callable[[dict[str, Any]], dict[str, Any]],
    search_space: dict[str, Iterable[Any]],
    score_col: str,
    maximize: bool = True,
    static_params: dict[str, Any] | None = None,
) -> TuningResult:
    rows: list[dict[str, Any]] = []
    static_params = static_params or {}

    for params in parameter_grid(search_space):
        run_params = {**static_params, **params}
        result = runner(run_params)
        rows.append({**params, **result})

    results = pd.DataFrame(rows)
    if results.empty or score_col not in results.columns:
        return TuningResult(results, None, {})

    idx = results[score_col].idxmax() if maximize else results[score_col].idxmin()
    best = results.loc[idx]
    best_params = {key: best[key] for key in search_space.keys() if key in best.index}
    return TuningResult(results, best, best_params)


def select_best_by_validation(
    results: pd.DataFrame,
    score_col: str = "macro_f1",
    maximize: bool = True,
) -> pd.Series:
    if results.empty:
        raise ValueError("No tuning results available.")
    if score_col not in results.columns:
        raise ValueError(f"Missing score column: {score_col}")
    idx = results[score_col].idxmax() if maximize else results[score_col].idxmin()
    return results.loc[idx]

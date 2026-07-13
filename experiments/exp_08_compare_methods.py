from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from nbfl.comparison import build_comparison, save_comparison_run, selected_profiles
from nbfl.io import ensure_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Collect and compare final metrics from the NBFL baseline and proposed-method experiments."
    )
    parser.add_argument("--results-root", type=Path, default=Path("outputs"), help="Root directory containing method output folders.")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/comparison"), help="Directory for comparison tables and figures.")
    parser.add_argument(
        "--methods",
        nargs="+",
        default=["local_only", "central_mdlp", "central_same_preprocessing", "fl_counting", "fl_dirsign"],
        help="Methods to compare. Available: local_only central_mdlp central_same_preprocessing fl_counting fl_dirsign",
    )
    parser.add_argument("--datasets", nargs="+", default=None, help="Optional dataset subset, e.g. breast_cancer adult_income.")
    parser.add_argument("--primary-metric", default="macro_f1", help="Metric used for ranking methods within datasets.")
    parser.add_argument(
        "--plot-metrics",
        nargs="+",
        default=["accuracy", "balanced_accuracy", "macro_f1", "weighted_f1"],
        help="Metrics for grouped-bar, heatmap and delta figures.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ensure_dir(args.output_dir)
    result = build_comparison(
        results_root=args.results_root,
        methods=args.methods,
        datasets=args.datasets,
        primary_metric=args.primary_metric,
    )
    params = {
        "results_root": str(args.results_root),
        "output_dir": str(args.output_dir),
        "methods": args.methods,
        "datasets": args.datasets,
        "primary_metric": args.primary_metric,
        "plot_metrics": args.plot_metrics,
        "method_profiles": [profile.__dict__ for profile in selected_profiles(args.methods)],
    }
    save_comparison_run(result, args.output_dir, params=params, metrics_to_plot=args.plot_metrics)

    print("\nResult availability:")
    if result.availability.empty:
        print("No result directories were found.")
    else:
        print(result.availability[["method", "dataset", "status"]].to_string(index=False))

    print("\nPublication metrics table:")
    if result.publication_table.empty:
        print("No final_metrics.csv files were available. Run the baseline/proposed experiments first.")
    else:
        print(result.publication_table.to_string(index=False))
        print(f"\nSaved comparison output to: {args.output_dir}")


if __name__ == "__main__":
    main()

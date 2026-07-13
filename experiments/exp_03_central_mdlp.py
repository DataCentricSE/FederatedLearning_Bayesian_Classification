from __future__ import annotations

import argparse
from dataclasses import asdict
from itertools import product
from pathlib import Path

import pandas as pd

from nbfl.central_baselines import CentralCategoricalNBPipeline, CentralNBConfig, TreeDiscretizerConfig
from nbfl.data_registry import DATASET_REGISTRY, download_dataset, get_dataset_config
from nbfl.datasets import load_csv_dataset, make_train_validation_test_split
from nbfl.evaluation import add_run_metadata, evaluate_predictions
from nbfl.io import ensure_dir, save_dataframe, save_json
from nbfl.plotting import plot_confusion_matrix, plot_metric_by_parameter, plot_per_class_metric, save_current_figure


DEFAULT_GRID = {
    "alpha": [0.01, 0.1],
    "max_leaf_nodes": [8, 16],
    "min_samples_leaf_ratio": [0.005],
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Centralized supervised-discretized CategoricalNB baseline.")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-root", type=Path, default=Path("outputs/central_mdlp"))
    parser.add_argument("--dataset", type=str, default="all", help="Dataset name or 'all'.")
    parser.add_argument("--download-missing", action="store_true")
    parser.add_argument("--include-kaggle", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--validation-size", type=float, default=0.2)
    parser.add_argument("--selection-metric", type=str, default="macro_f1")
    parser.add_argument("--max-rows", type=int, default=None, help="Optional development limit for quick tests.")
    return parser.parse_args()


def parameter_grid() -> list[dict]:
    keys = list(DEFAULT_GRID)
    return [dict(zip(keys, values)) for values in product(*(DEFAULT_GRID[k] for k in keys))]


def run_dataset(name: str, args: argparse.Namespace) -> dict:
    config = get_dataset_config(name, args.data_dir)
    path = Path(config.path)
    if not path.exists():
        if not args.download_missing:
            return {"dataset": name, "status": f"SKIPPED_MISSING_DATA: {path}"}
        source = DATASET_REGISTRY[name]
        if source.requires_kaggle and not args.include_kaggle:
            return {"dataset": name, "status": "SKIPPED_REQUIRES_KAGGLE"}
        download_dataset(name, args.data_dir, overwrite=False)

    bundle = load_csv_dataset(config)
    frame = bundle.frame
    if args.max_rows is not None and len(frame) > args.max_rows:
        frame = frame.sample(args.max_rows, random_state=args.seed).reset_index(drop=True)
        bundle = type(bundle)(
            name=bundle.name,
            frame=frame,
            target_col=bundle.target_col,
            feature_cols=[c for c in frame.columns if c != bundle.target_col],
            class_names=bundle.class_names,
            label_encoder=bundle.label_encoder,
        )

    split = make_train_validation_test_split(
        bundle,
        config=type("SplitCfg", (), {
            "test_size": args.test_size,
            "validation_size": args.validation_size,
            "random_state": args.seed,
            "stratify": True,
        })(),
    )

    run_dir = args.output_root / name
    for subdir in ["tables", "figures", "params", "logs"]:
        ensure_dir(run_dir / subdir)

    tuning_rows = []
    best = None
    train_for_tuning = split.train
    validation = split.validation if split.validation is not None else split.test

    for params in parameter_grid():
        model_config = CentralNBConfig(
            alpha=params["alpha"],
            force_alpha=True,
            discretizer=TreeDiscretizerConfig(
                max_leaf_nodes=params["max_leaf_nodes"],
                min_samples_leaf_ratio=params["min_samples_leaf_ratio"],
                random_state=args.seed,
            ),
        )
        model = CentralCategoricalNBPipeline(model_config).fit(train_for_tuning, split.target_col)
        y_pred = model.predict(validation)
        result = evaluate_predictions(validation[split.target_col], y_pred, class_names=split.class_names)
        metrics = result.metrics.iloc[0].to_dict()
        row = {"dataset": name, "seed": args.seed, **params, **metrics}
        tuning_rows.append(row)
        score = metrics[args.selection_metric]
        if best is None or score > best["score"]:
            best = {"score": score, "params": params, "model_config": model_config}

    if best is None:
        return {"dataset": name, "status": "FAILED_NO_TUNING_RESULT"}

    tuning_df = pd.DataFrame(tuning_rows).sort_values(args.selection_metric, ascending=False)
    save_dataframe(tuning_df, run_dir / "tables" / "tuning_results.csv")

    final_train = pd.concat([split.train, split.validation], ignore_index=True) if split.validation is not None else split.train
    final_model = CentralCategoricalNBPipeline(best["model_config"]).fit(final_train, split.target_col)
    y_pred_test = final_model.predict(split.test)
    final_result = evaluate_predictions(split.test[split.target_col], y_pred_test, class_names=split.class_names)

    final_metrics = add_run_metadata(
        final_result.metrics,
        {
            "dataset": name,
            "experiment": "central_mdlp_tree_nb",
            "seed": args.seed,
            "selection_metric": args.selection_metric,
            "validation_score": best["score"],
        },
    )
    save_dataframe(final_metrics, run_dir / "tables" / "final_metrics.csv")
    save_dataframe(final_result.classification_report, run_dir / "tables" / "classification_report.csv")
    save_dataframe(final_result.confusion_matrix, run_dir / "tables" / "confusion_matrix.csv", index=True)
    save_dataframe(final_model.discretization_report(), run_dir / "tables" / "discretization_report.csv")

    params_to_save = {
        "dataset": DATASET_REGISTRY[name],
        "seed": args.seed,
        "split": {
            "test_size": args.test_size,
            "validation_size": args.validation_size,
            "train_rows": len(split.train),
            "validation_rows": 0 if split.validation is None else len(split.validation),
            "test_rows": len(split.test),
        },
        "best_params": best["params"],
        "model_params": final_model.params(),
        "class_names": split.class_names,
        "feature_count": len(split.feature_cols),
    }
    save_json(params_to_save, run_dir / "params" / "run_params.json")

    plot_confusion_matrix(final_result.confusion_matrix, title=f"{name} — centralized baseline confusion matrix")
    save_current_figure(run_dir / "figures" / "confusion_matrix.png")
    plot_confusion_matrix(final_result.confusion_matrix, title=f"{name} — normalized confusion matrix", normalize=True)
    save_current_figure(run_dir / "figures" / "confusion_matrix_normalized.png")
    plot_per_class_metric(final_result.classification_report, metric_col="f1-score", title=f"{name} — per-class F1")
    save_current_figure(run_dir / "figures" / "per_class_f1.png")

    if "max_leaf_nodes" in tuning_df.columns:
        grouped = tuning_df.groupby("max_leaf_nodes", as_index=False)[args.selection_metric].max()
        plot_metric_by_parameter(grouped, "max_leaf_nodes", args.selection_metric, title=f"{name} — best {args.selection_metric} by tree leaves")
        save_current_figure(run_dir / "figures" / "tuning_max_leaf_nodes.png")

    return {
        "dataset": name,
        "status": "OK",
        "best_params": best["params"],
        "validation_score": best["score"],
        "test_metrics_path": str(run_dir / "tables" / "final_metrics.csv"),
    }


def main() -> None:
    args = parse_args()
    ensure_dir(args.output_root)
    dataset_names = list(DATASET_REGISTRY) if args.dataset == "all" else [args.dataset]
    summary = [run_dataset(name, args) for name in dataset_names]
    save_json(summary, args.output_root / "run_summary.json")
    print(pd.DataFrame(summary).to_string(index=False))


if __name__ == "__main__":
    main()

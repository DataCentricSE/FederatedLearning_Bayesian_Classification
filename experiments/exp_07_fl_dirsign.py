from __future__ import annotations

import argparse
from itertools import product
from pathlib import Path

import pandas as pd

from nbfl.binning import binning_specs_to_frame, fit_federated_binning
from nbfl.config import BinningConfig, DirSignConfig, HashingConfig, NaiveBayesConfig, PartitionConfig, SplitConfig
from nbfl.data_registry import DATASET_REGISTRY, download_dataset, get_dataset_config
from nbfl.datasets import DatasetBundle, load_csv_dataset, make_train_validation_test_split
from nbfl.evaluation import add_run_metadata, evaluate_predictions
from nbfl.fl_dirsign_baselines import FederatedDirSignNBConfig, FederatedDirSignNBPipeline
from nbfl.hashing import hashing_summary_to_frame
from nbfl.io import ensure_dir, save_dataframe, save_json
from nbfl.partitioning import partition_clients, summarize_partitions
from nbfl.plotting import (
    plot_binning_score_curves,
    plot_client_class_heatmap,
    plot_confusion_matrix,
    plot_dirsign_convergence,
    plot_hash_collision_summary,
    plot_metric_by_parameter,
    plot_per_class_metric,
    plot_tuning_heatmap,
    save_current_figure,
)


def log(message: str) -> None:
    print(f"[fl_dirsign] {message}", flush=True)


DEFAULT_GRID = {
    "alpha": [0.01, 0.1],
    "eta": [0.02, 0.05],
    "max_rounds": [50],
    "binning_metric": ["balanced_variance_gm"],
    "n_width_candidates": [8],
    "max_bins": [128],
    "n_hash_features": [512, 1024],
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Federated CategoricalNB with direction-based PMF aggregation.")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-root", type=Path, default=Path("outputs/fl_dirsign"))
    parser.add_argument("--dataset", type=str, default="all", help="Dataset name or 'all'.")
    parser.add_argument("--download-missing", action="store_true")
    parser.add_argument("--include-kaggle", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--validation-size", type=float, default=0.2)
    parser.add_argument("--selection-metric", type=str, default="macro_f1")
    parser.add_argument("--max-rows", type=int, default=None, help="Optional development limit for quick tests.")
    parser.add_argument("--n-clients", type=int, default=8)
    parser.add_argument("--partition-mode", choices=["random", "dirichlet"], default="random")
    parser.add_argument("--dirichlet-alpha", type=float, default=0.7)
    parser.add_argument("--min-client-size", type=int, default=10)
    parser.add_argument("--top-binning-curves", type=int, default=6)
    parser.add_argument("--convergence-threshold", type=float, default=1e-6)
    parser.add_argument("--delta", type=float, default=1e-12)
    return parser.parse_args()


def parameter_grid() -> list[dict]:
    keys = list(DEFAULT_GRID)
    return [dict(zip(keys, values)) for values in product(*(DEFAULT_GRID[k] for k in keys))]


def build_model_config(params: dict, args: argparse.Namespace) -> FederatedDirSignNBConfig:
    return FederatedDirSignNBConfig(
        binning=BinningConfig(
            metric=params["binning_metric"],
            n_unique_threshold=30,
            n_width_candidates=int(params["n_width_candidates"]),
            max_bins=int(params["max_bins"]),
            min_samples_per_bin_rate=0.005,
            min_samples_per_bin_abs=5,
        ),
        hashing=HashingConfig(n_hash_features=int(params["n_hash_features"])),
        nb=NaiveBayesConfig(alpha=float(params["alpha"])),
        partition=PartitionConfig(
            n_clients=args.n_clients,
            mode=args.partition_mode,
            dirichlet_alpha=args.dirichlet_alpha,
            min_client_size=args.min_client_size,
            random_state=args.seed,
        ),
        dirsign=DirSignConfig(
            eta=float(params["eta"]),
            max_rounds=int(params["max_rounds"]),
            convergence_threshold=float(args.convergence_threshold),
            delta=float(args.delta),
        ),
    )


def run_dataset(name: str, args: argparse.Namespace) -> dict:
    log(f"Starting dataset: {name}")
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
    if args.max_rows is not None and len(bundle.frame) > args.max_rows:
        frame = bundle.frame.sample(args.max_rows, random_state=args.seed).reset_index(drop=True)
        bundle = DatasetBundle(
            name=bundle.name,
            frame=frame,
            target_col=bundle.target_col,
            feature_cols=[c for c in frame.columns if c != bundle.target_col],
            class_names=bundle.class_names,
            label_encoder=bundle.label_encoder,
        )

    split = make_train_validation_test_split(
        bundle,
        SplitConfig(
            test_size=args.test_size,
            validation_size=args.validation_size,
            random_state=args.seed,
            stratify=True,
        ),
    )

    run_dir = args.output_root / name
    for subdir in ["tables", "figures", "params", "logs"]:
        ensure_dir(run_dir / subdir)

    tuning_rows: list[dict] = []
    best: dict | None = None
    train_for_tuning = split.train
    validation = split.validation if split.validation is not None else split.test
    class_labels = sorted(split.train[split.target_col].unique().tolist())

    base_partition_config = PartitionConfig(
        n_clients=args.n_clients,
        mode=args.partition_mode,
        dirichlet_alpha=args.dirichlet_alpha,
        min_client_size=args.min_client_size,
        random_state=args.seed,
    )
    tuning_partitions = partition_clients(train_for_tuning, split.target_col, base_partition_config)
    binning_cache: dict[tuple, object] = {}

    for params in parameter_grid():
        log(f"Tuning params: {params}")
        model_config = build_model_config(params, args)
        binning_key = (
            model_config.binning.metric,
            model_config.binning.n_unique_threshold,
            model_config.binning.n_width_candidates,
            model_config.binning.max_bins,
            model_config.binning.min_samples_per_bin_rate,
            model_config.binning.min_samples_per_bin_abs,
        )
        if binning_key not in binning_cache:
            log(f"Fitting score-based binning: {binning_key}")
            binning_cache[binning_key] = fit_federated_binning(tuning_partitions, split.target_col, model_config.binning)
        model = FederatedDirSignNBPipeline(model_config).fit(
            train_for_tuning,
            split.target_col,
            class_labels=class_labels,
            partitions=tuning_partitions,
            binning_result=binning_cache[binning_key],
        )
        y_pred = model.predict(validation)
        result = evaluate_predictions(validation[split.target_col], y_pred, class_names=split.class_names)
        metrics = result.metrics.iloc[0].to_dict()
        history = model._artifacts().dirsign_result.history
        row = {
            "dataset": name,
            "seed": args.seed,
            "n_clients": args.n_clients,
            "partition_mode": args.partition_mode,
            "dirichlet_alpha": args.dirichlet_alpha,
            "dirsign_rounds": int(len(history)),
            "dirsign_final_max_abs_update": float(history["max_abs_update"].iloc[-1]) if not history.empty else pd.NA,
            "dirsign_final_mean_abs_update": float(history["mean_abs_update"].iloc[-1]) if not history.empty else pd.NA,
            **params,
            **metrics,
        }
        tuning_rows.append(row)
        score = metrics[args.selection_metric]
        if best is None or score > best["score"]:
            best = {"score": score, "params": params, "model_config": model_config, "binning_key": binning_key}

    if best is None:
        return {"dataset": name, "status": "FAILED_NO_TUNING_RESULT"}

    tuning_df = pd.DataFrame(tuning_rows).sort_values(args.selection_metric, ascending=False)
    save_dataframe(tuning_df, run_dir / "tables" / "tuning_results.csv")

    log("Refitting final DirSign model on train+validation data")
    final_train = pd.concat([split.train, split.validation], ignore_index=True) if split.validation is not None else split.train
    final_class_labels = sorted(final_train[split.target_col].unique().tolist())
    final_partitions = partition_clients(final_train, split.target_col, best["model_config"].partition)
    selected_binning = binning_cache[best["binning_key"]]
    final_model = FederatedDirSignNBPipeline(best["model_config"]).fit(
        final_train,
        split.target_col,
        class_labels=final_class_labels,
        partitions=final_partitions,
        binning_result=selected_binning,
    )
    y_pred_test = final_model.predict(split.test)
    final_result = evaluate_predictions(split.test[split.target_col], y_pred_test, class_names=split.class_names)

    final_history = final_model._artifacts().dirsign_result.history
    final_metrics = add_run_metadata(
        final_result.metrics,
        {
            "dataset": name,
            "experiment": "fl_dirsign_nb",
            "seed": args.seed,
            "selection_metric": args.selection_metric,
            "validation_score": best["score"],
            "n_clients": args.n_clients,
            "partition_mode": args.partition_mode,
            "dirichlet_alpha": args.dirichlet_alpha,
            "aggregation": "dirsign",
            "dirsign_rounds": int(len(final_history)),
            "dirsign_final_max_abs_update": float(final_history["max_abs_update"].iloc[-1]) if not final_history.empty else pd.NA,
        },
    )
    log("Saving final tables")
    save_dataframe(final_metrics, run_dir / "tables" / "final_metrics.csv")
    save_dataframe(final_result.classification_report, run_dir / "tables" / "classification_report.csv")
    save_dataframe(final_result.confusion_matrix, run_dir / "tables" / "confusion_matrix.csv", index=True)

    artifacts = final_model._artifacts()
    partition_summary = summarize_partitions(artifacts.partitions, split.target_col, split.class_names)
    save_dataframe(partition_summary.client_sizes, run_dir / "tables" / "client_sizes.csv")
    save_dataframe(partition_summary.class_counts, run_dir / "tables" / "client_class_counts.csv", index=True)
    save_dataframe(partition_summary.class_proportions, run_dir / "tables" / "client_class_proportions.csv", index=True)
    save_dataframe(artifacts.local_class_counts_frame(), run_dir / "tables" / "local_nb_class_counts.csv")
    save_dataframe(artifacts.local_model_sizes_frame(), run_dir / "tables" / "local_nb_model_sizes.csv")
    save_dataframe(artifacts.communication_profile_frame(), run_dir / "tables" / "dirsign_communication_profile.csv")
    save_dataframe(artifacts.dirsign_result.history, run_dir / "tables" / "dirsign_history.csv")

    save_dataframe(artifacts.binning_result.score_table, run_dir / "tables" / "binning_local_scores.csv")
    aggregated_scores = final_model.binning_aggregated_scores()
    save_dataframe(aggregated_scores, run_dir / "tables" / "binning_aggregated_scores.csv")
    save_dataframe(binning_specs_to_frame(artifacts.binning_result.specs), run_dir / "tables" / "binning_specs.csv")
    save_dataframe(artifacts.binning_result.feature_ranges, run_dir / "tables" / "binning_feature_ranges.csv")

    if artifacts.hashing_summary is not None:
        hash_summary = hashing_summary_to_frame(artifacts.hashing_summary)
        if not hash_summary.empty:
            hash_summary["collision_rate"] = hash_summary["estimated_collisions"] / hash_summary["unique_input_values"].replace(0, pd.NA)
            hash_summary["hash_space"] = artifacts.hashing_summary.n_hash_features
        save_dataframe(hash_summary, run_dir / "tables" / "hashing_summary.csv")
    else:
        hash_summary = pd.DataFrame()
        save_dataframe(hash_summary, run_dir / "tables" / "hashing_summary.csv")

    params_to_save = {
        "dataset": DATASET_REGISTRY[name],
        "seed": args.seed,
        "split": {
            "test_size": args.test_size,
            "validation_size": args.validation_size,
            "train_rows": len(split.train),
            "validation_rows": 0 if split.validation is None else len(split.validation),
            "test_rows": len(split.test),
            "final_train_rows": len(final_train),
        },
        "best_params": best["params"],
        "model_params": final_model.params(),
        "class_names": split.class_names,
        "feature_count": len(split.feature_cols),
        "client_sizes": partition_summary.client_sizes.to_dict(orient="records"),
        "client_class_counts": partition_summary.class_counts.reset_index().to_dict(orient="records") if not partition_summary.class_counts.empty else [],
        "aggregation_note": "DirSign is the proposed direction-based PMF aggregation. It communicates normalized directions rather than local counts or probabilities.",
    }
    save_json(params_to_save, run_dir / "params" / "run_params.json")

    log("Saving figures")
    plot_confusion_matrix(final_result.confusion_matrix, title=f"{name} — FL DirSign NB confusion matrix")
    save_current_figure(run_dir / "figures" / "confusion_matrix.png")
    plot_confusion_matrix(final_result.confusion_matrix, title=f"{name} — normalized confusion matrix", normalize=True)
    save_current_figure(run_dir / "figures" / "confusion_matrix_normalized.png")
    plot_per_class_metric(final_result.classification_report, metric_col="f1-score", title=f"{name} — per-class F1")
    save_current_figure(run_dir / "figures" / "per_class_f1.png")
    plot_client_class_heatmap(partition_summary.class_counts, title=f"{name} — client class counts")
    save_current_figure(run_dir / "figures" / "client_class_counts.png")
    plot_client_class_heatmap(partition_summary.class_proportions, title=f"{name} — client class proportions", normalize=False)
    save_current_figure(run_dir / "figures" / "client_class_proportions.png")
    plot_hash_collision_summary(hash_summary, title=f"{name} — SHA-256 hash collision summary")
    save_current_figure(run_dir / "figures" / "hash_collision_summary.png")
    plot_dirsign_convergence(artifacts.dirsign_result.history, title=f"{name} — DirSign convergence")
    save_current_figure(run_dir / "figures" / "dirsign_convergence.png")

    specs_frame = binning_specs_to_frame(artifacts.binning_result.specs).sort_values("score", ascending=False) if artifacts.binning_result.specs else pd.DataFrame()
    for feature in specs_frame.get("feature", pd.Series(dtype=str)).head(args.top_binning_curves).tolist():
        safe_name = str(feature).replace("/", "_").replace("\\", "_").replace(" ", "_")[:80]
        plot_binning_score_curves(aggregated_scores, feature, title=f"{name} — binning score: {feature}")
        save_current_figure(run_dir / "figures" / f"binning_score_{safe_name}.png")

    if "n_hash_features" in tuning_df.columns:
        grouped_hash = tuning_df.groupby("n_hash_features", as_index=False)[args.selection_metric].max()
        plot_metric_by_parameter(grouped_hash, "n_hash_features", args.selection_metric, title=f"{name} — best {args.selection_metric} by hash space")
        save_current_figure(run_dir / "figures" / "tuning_hash_space.png")
    if "eta" in tuning_df.columns:
        grouped_eta = tuning_df.groupby("eta", as_index=False)[args.selection_metric].max()
        plot_metric_by_parameter(grouped_eta, "eta", args.selection_metric, title=f"{name} — best {args.selection_metric} by DirSign eta")
        save_current_figure(run_dir / "figures" / "tuning_eta.png")
    if {"eta", "n_hash_features"}.issubset(tuning_df.columns) and tuning_df["eta"].nunique() > 1 and tuning_df["n_hash_features"].nunique() > 1:
        plot_tuning_heatmap(tuning_df, "eta", "n_hash_features", args.selection_metric, title=f"{name} — DirSign tuning surface")
        save_current_figure(run_dir / "figures" / "tuning_eta_vs_hash.png")

    log(f"Finished dataset: {name}")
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

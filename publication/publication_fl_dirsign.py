from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from nbfl.binning import binning_specs_to_frame
from nbfl.config import BinningConfig, DirSignConfig, HashingConfig, NaiveBayesConfig, PartitionConfig, SplitConfig
from nbfl.data_registry import DATASET_REGISTRY, download_dataset, get_dataset_config
from nbfl.datasets import DatasetBundle, load_csv_dataset, make_train_validation_test_split
from nbfl.evaluation import add_run_metadata, evaluate_predictions
from nbfl.fl_dirsign_baselines import FederatedDirSignNBConfig, FederatedDirSignNBPipeline
from nbfl.hashing import hashing_summary_to_frame
from nbfl.io import ensure_dir, save_dataframe, save_json
from nbfl.partitioning import summarize_partitions
from nbfl.plotting import (
    plot_binning_score_curves,
    plot_client_class_heatmap,
    plot_confusion_matrix,
    plot_dirsign_convergence,
    plot_hash_collision_summary,
    plot_per_class_metric,
    save_current_figure,
)


def log(message: str) -> None:
    print(f"[publication_dirsign] {message}", flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Clean publication pipeline for Federated Naive Bayes with score-based binning, "
            "SHA-256 hashing and direction-based PMF aggregation. No grid-search is performed."
        )
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-root", type=Path, default=Path("outputs/publication_fl_dirsign"))
    parser.add_argument("--dataset", type=str, required=True, help="Dataset name: adult_income, breast_cancer, credit_score, cover_type, or all.")
    parser.add_argument("--download-missing", action="store_true")
    parser.add_argument("--include-kaggle", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--max-rows", type=int, default=None, help="Optional development limit. Omit for final publication runs.")

    parser.add_argument("--n-clients", type=int, default=8)
    parser.add_argument("--partition-mode", choices=["random", "dirichlet"], default="random")
    parser.add_argument("--dirichlet-alpha", type=float, default=0.7)
    parser.add_argument("--min-client-size", type=int, default=10)

    parser.add_argument("--binning-metric", type=str, default="balanced_variance_gm")
    parser.add_argument("--n-width-candidates", type=int, default=8)
    parser.add_argument("--max-bins", type=int, default=128)
    parser.add_argument("--n-unique-threshold", type=int, default=30)
    parser.add_argument("--min-samples-per-bin-rate", type=float, default=0.005)
    parser.add_argument("--min-samples-per-bin-abs", type=int, default=5)

    parser.add_argument("--n-hash-features", type=int, default=1024)
    parser.add_argument("--alpha", type=float, default=0.01, help="CategoricalNB additive smoothing.")
    parser.add_argument("--eta", type=float, default=0.05, help="DirSign PMF update step size.")
    parser.add_argument("--max-rounds", type=int, default=50)
    parser.add_argument("--convergence-threshold", type=float, default=1e-6)
    parser.add_argument("--delta", type=float, default=1e-12, help="DirSign numerical stabilization constant.")
    parser.add_argument("--top-binning-curves", type=int, default=6)
    return parser.parse_args()


def build_config(args: argparse.Namespace) -> FederatedDirSignNBConfig:
    return FederatedDirSignNBConfig(
        binning=BinningConfig(
            metric=args.binning_metric,
            n_unique_threshold=args.n_unique_threshold,
            n_width_candidates=args.n_width_candidates,
            max_bins=args.max_bins,
            min_samples_per_bin_rate=args.min_samples_per_bin_rate,
            min_samples_per_bin_abs=args.min_samples_per_bin_abs,
        ),
        hashing=HashingConfig(n_hash_features=args.n_hash_features),
        nb=NaiveBayesConfig(alpha=args.alpha),
        partition=PartitionConfig(
            n_clients=args.n_clients,
            mode=args.partition_mode,
            dirichlet_alpha=args.dirichlet_alpha,
            min_client_size=args.min_client_size,
            random_state=args.seed,
        ),
        dirsign=DirSignConfig(
            eta=args.eta,
            max_rounds=args.max_rounds,
            convergence_threshold=args.convergence_threshold,
            delta=args.delta,
        ),
    )


def load_bundle(name: str, args: argparse.Namespace) -> DatasetBundle | None:
    config = get_dataset_config(name, args.data_dir)
    path = Path(config.path)
    if not path.exists():
        if not args.download_missing:
            log(f"Skipping {name}: missing dataset file: {path}")
            return None
        source = DATASET_REGISTRY[name]
        if source.requires_kaggle and not args.include_kaggle:
            log(f"Skipping {name}: Kaggle dataset requires --include-kaggle or manual CSV placement.")
            return None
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
    return bundle


def run_dataset(name: str, args: argparse.Namespace) -> dict:
    log(f"Starting clean publication run: {name}")
    bundle = load_bundle(name, args)
    if bundle is None:
        return {"dataset": name, "status": "SKIPPED"}

    split = make_train_validation_test_split(
        bundle,
        SplitConfig(test_size=args.test_size, validation_size=0.0, random_state=args.seed, stratify=True),
    )
    model_config = build_config(args)
    model = FederatedDirSignNBPipeline(model_config)
    class_labels = sorted(split.train[split.target_col].unique().tolist())
    model.fit(split.train, split.target_col, class_labels=class_labels)

    y_pred = model.predict(split.test)
    result = evaluate_predictions(split.test[split.target_col], y_pred, class_names=split.class_names)
    artifacts = model._artifacts()
    partition_summary = summarize_partitions(artifacts.partitions, split.target_col, split.class_names)
    history = artifacts.dirsign_result.history

    run_dir = args.output_root / name
    for subdir in ["tables", "figures", "params"]:
        ensure_dir(run_dir / subdir)

    final_metrics = add_run_metadata(
        result.metrics,
        {
            "dataset": name,
            "experiment": "publication_fl_dirsign_nb",
            "seed": args.seed,
            "n_clients": args.n_clients,
            "partition_mode": args.partition_mode,
            "dirichlet_alpha": args.dirichlet_alpha,
            "aggregation": "dirsign_direction_based_pmf",
            "dirsign_rounds": int(len(history)),
            "dirsign_final_max_abs_update": float(history["max_abs_update"].iloc[-1]) if not history.empty else pd.NA,
            "dirsign_final_mean_abs_update": float(history["mean_abs_update"].iloc[-1]) if not history.empty else pd.NA,
            "dirsign_final_relative_pmf_change": float(history["relative_pmf_change"].iloc[-1]) if not history.empty else pd.NA,
            "n_hash_features": args.n_hash_features,
            "alpha": args.alpha,
            "eta": args.eta,
            "max_rounds": args.max_rounds,
            "binning_metric": args.binning_metric,
            "n_width_candidates": args.n_width_candidates,
            "max_bins": args.max_bins,
        },
    )

    log("Saving tables")
    save_dataframe(final_metrics, run_dir / "tables" / "final_metrics.csv")
    save_dataframe(result.classification_report, run_dir / "tables" / "classification_report.csv")
    save_dataframe(result.confusion_matrix, run_dir / "tables" / "confusion_matrix.csv", index=True)
    save_dataframe(partition_summary.client_sizes, run_dir / "tables" / "client_sizes.csv")
    save_dataframe(partition_summary.class_counts, run_dir / "tables" / "client_class_counts.csv", index=True)
    save_dataframe(partition_summary.class_proportions, run_dir / "tables" / "client_class_proportions.csv", index=True)
    save_dataframe(artifacts.local_class_counts_frame(), run_dir / "tables" / "local_nb_class_counts.csv")
    save_dataframe(artifacts.local_model_sizes_frame(), run_dir / "tables" / "local_nb_model_sizes.csv")
    save_dataframe(artifacts.communication_profile_frame(), run_dir / "tables" / "dirsign_communication_profile.csv")
    save_dataframe(history, run_dir / "tables" / "dirsign_history.csv")

    save_dataframe(artifacts.binning_result.score_table, run_dir / "tables" / "binning_local_scores.csv")
    aggregated_scores = model.binning_aggregated_scores()
    save_dataframe(aggregated_scores, run_dir / "tables" / "binning_aggregated_scores.csv")
    save_dataframe(binning_specs_to_frame(artifacts.binning_result.specs), run_dir / "tables" / "binning_specs.csv")
    save_dataframe(artifacts.binning_result.feature_ranges, run_dir / "tables" / "binning_feature_ranges.csv")

    if artifacts.hashing_summary is not None:
        hash_summary = hashing_summary_to_frame(artifacts.hashing_summary)
        if not hash_summary.empty:
            hash_summary["collision_rate"] = hash_summary["estimated_collisions"] / hash_summary["unique_input_values"].replace(0, pd.NA)
            hash_summary["hash_space"] = artifacts.hashing_summary.n_hash_features
    else:
        hash_summary = pd.DataFrame()
    save_dataframe(hash_summary, run_dir / "tables" / "hashing_summary.csv")

    params = {
        "purpose": "Clean, non-tuning publication pipeline for the proposed FLNB-DirSign method.",
        "dataset": DATASET_REGISTRY[name],
        "class_names": split.class_names,
        "split": {
            "test_size": args.test_size,
            "train_rows": len(split.train),
            "test_rows": len(split.test),
            "validation_rows": 0,
            "note": "No validation split is used in this clean publication script; parameters are fixed by command-line/configuration.",
        },
        "model_params": model.params(),
        "client_sizes": partition_summary.client_sizes.to_dict(orient="records"),
        "client_class_counts": partition_summary.class_counts.reset_index().to_dict(orient="records") if not partition_summary.class_counts.empty else [],
        "method_note": (
            "The server receives normalized PMF correction directions and class supports rather than local raw samples, "
            "full local count tables or local probability tables. SHA-256 hashing is used for deterministic "
            "cross-client categorical consistency, not as a standalone formal privacy guarantee."
        ),
    }
    save_json(params, run_dir / "params" / "publication_run_params.json")

    log("Saving figures")
    plot_confusion_matrix(result.confusion_matrix, title=f"{name} — FLNB-DirSign confusion matrix")
    save_current_figure(run_dir / "figures" / "confusion_matrix.png")
    plot_confusion_matrix(result.confusion_matrix, title=f"{name} — normalized confusion matrix", normalize=True)
    save_current_figure(run_dir / "figures" / "confusion_matrix_normalized.png")
    plot_per_class_metric(result.classification_report, metric_col="f1-score", title=f"{name} — per-class F1")
    save_current_figure(run_dir / "figures" / "per_class_f1.png")
    plot_client_class_heatmap(partition_summary.class_counts, title=f"{name} — client class counts")
    save_current_figure(run_dir / "figures" / "client_class_counts.png")
    plot_client_class_heatmap(partition_summary.class_proportions, title=f"{name} — client class proportions", normalize=False)
    save_current_figure(run_dir / "figures" / "client_class_proportions.png")
    plot_hash_collision_summary(hash_summary, title=f"{name} — SHA-256 hash collision summary")
    save_current_figure(run_dir / "figures" / "hash_collision_summary.png")
    plot_dirsign_convergence(history, title=f"{name} — DirSign convergence")
    save_current_figure(run_dir / "figures" / "dirsign_convergence.png")

    specs_frame = binning_specs_to_frame(artifacts.binning_result.specs).sort_values("score", ascending=False) if artifacts.binning_result.specs else pd.DataFrame()
    for feature in specs_frame.get("feature", pd.Series(dtype=str)).head(args.top_binning_curves).tolist():
        safe_name = str(feature).replace("/", "_").replace("\\", "_").replace(" ", "_")[:80]
        plot_binning_score_curves(aggregated_scores, feature, title=f"{name} — binning score: {feature}")
        save_current_figure(run_dir / "figures" / f"binning_score_{safe_name}.png")

    log(f"Finished clean publication run: {name}")
    return {"dataset": name, "status": "OK", "metrics_path": str(run_dir / "tables" / "final_metrics.csv")}


def main() -> None:
    args = parse_args()
    ensure_dir(args.output_root)
    dataset_names = list(DATASET_REGISTRY) if args.dataset == "all" else [args.dataset]
    summary = [run_dataset(name, args) for name in dataset_names]
    save_json(summary, args.output_root / "publication_run_summary.json")
    print(pd.DataFrame(summary).to_string(index=False))


if __name__ == "__main__":
    main()

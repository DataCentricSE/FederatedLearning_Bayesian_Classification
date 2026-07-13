from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import make_classification

from nbfl.aggregation import aggregate_dirsign
from nbfl.binning import aggregate_binning_scores, binning_specs_to_frame, fit_federated_binning
from nbfl.config import BinningConfig, DatasetConfig, DirSignConfig, HashingConfig, NaiveBayesConfig, PartitionConfig, SplitConfig
from nbfl.datasets import load_csv_dataset, make_train_validation_test_split, split_xy
from nbfl.evaluation import evaluate_predictions
from nbfl.hashing import hashing_summary_to_frame
from nbfl.io import save_dataframe, save_json
from nbfl.naive_bayes import fit_categorical_nb_counts, infer_n_categories
from nbfl.partitioning import partition_clients, summarize_partitions
from nbfl.plotting import (
    plot_binning_score_curves,
    plot_client_class_heatmap,
    plot_confusion_matrix,
    plot_dirsign_convergence,
    plot_hash_collision_summary,
    plot_per_class_metric,
    save_current_figure,
)
from nbfl.preprocessing import transform_for_categorical_nb
from nbfl.reporting import save_evaluation_run


def make_mixed_synthetic_dataset(path: Path, random_state: int = 42) -> None:
    rng = np.random.default_rng(random_state)
    x, y = make_classification(
        n_samples=900,
        n_features=6,
        n_informative=4,
        n_redundant=1,
        n_classes=3,
        class_sep=1.2,
        weights=[0.45, 0.35, 0.20],
        random_state=random_state,
    )
    frame = pd.DataFrame(x, columns=[f"num_{i}" for i in range(x.shape[1])])
    frame["cat_region"] = rng.choice(["north", "south", "east", "west"], size=len(frame), p=[0.35, 0.30, 0.20, 0.15])
    frame["cat_segment"] = np.where(frame["num_0"] > frame["num_0"].median(), "high", "low")
    frame["target"] = y
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)


def main() -> None:
    seed = 42
    output_root = Path("outputs/step2_smoke")
    data_path = output_root / "synthetic_mixed.csv"
    make_mixed_synthetic_dataset(data_path, random_state=seed)

    dataset = load_csv_dataset(DatasetConfig(name="synthetic_mixed", path=data_path, target_col="target"))
    split = make_train_validation_test_split(dataset, SplitConfig(test_size=0.2, validation_size=0.2, random_state=seed))

    partition_config = PartitionConfig(n_clients=5, mode="dirichlet", dirichlet_alpha=0.7, min_client_size=20, random_state=seed)
    partitions = partition_clients(split.train, split.target_col, partition_config)
    partition_summary = summarize_partitions(partitions, split.target_col, split.class_names)

    run_dir = output_root / "synthetic_mixed" / "dirsign_pipeline"
    for subdir in ["tables", "figures", "params"]:
        (run_dir / subdir).mkdir(parents=True, exist_ok=True)

    save_dataframe(partition_summary.class_counts, run_dir / "tables" / "client_class_counts.csv", index=True)
    save_dataframe(partition_summary.class_proportions, run_dir / "tables" / "client_class_proportions.csv", index=True)
    plot_client_class_heatmap(partition_summary.class_counts, title="Client class counts")
    save_current_figure(run_dir / "figures" / "client_class_counts.png")
    plot_client_class_heatmap(partition_summary.class_proportions, title="Client class proportions", normalize=False)
    save_current_figure(run_dir / "figures" / "client_class_proportions.png")

    binning_config = BinningConfig(metric="balanced_variance_gm", n_unique_threshold=20, n_width_candidates=8, max_bins=128)
    binning_result = fit_federated_binning(partitions, split.target_col, binning_config)
    aggregated_scores = aggregate_binning_scores(binning_result.score_table)
    save_dataframe(binning_result.score_table, run_dir / "tables" / "binning_local_scores.csv")
    save_dataframe(aggregated_scores, run_dir / "tables" / "binning_aggregated_scores.csv")
    save_dataframe(binning_specs_to_frame(binning_result.specs), run_dir / "tables" / "binning_specs.csv")
    save_dataframe(binning_result.feature_ranges, run_dir / "tables" / "binning_feature_ranges.csv")

    for feature in list(binning_result.specs.keys())[:4]:
        plot_binning_score_curves(aggregated_scores, feature)
        save_current_figure(run_dir / "figures" / f"binning_score_{feature}.png")

    hashing_config = HashingConfig(n_hash_features=512)
    train_preprocessed = transform_for_categorical_nb(split.train, split.target_col, binning_result.specs, hashing_config)
    test_preprocessed = transform_for_categorical_nb(split.test, split.target_col, binning_result.specs, hashing_config)

    if train_preprocessed.hashing_summary is not None:
        hash_summary = hashing_summary_to_frame(train_preprocessed.hashing_summary)
        save_dataframe(hash_summary, run_dir / "tables" / "hashing_summary.csv")
        plot_hash_collision_summary(hash_summary)
        save_current_figure(run_dir / "figures" / "hash_collision_summary.png")

    processed_partitions = []
    for part in partitions:
        processed = transform_for_categorical_nb(part.data, split.target_col, binning_result.specs, hashing_config)
        processed_partitions.append(processed.frame)

    x_train, _ = split_xy(train_preprocessed.frame, split.target_col)
    x_test, y_test = split_xy(test_preprocessed.frame, split.target_col)
    fixed_categories = {col: hashing_config.n_hash_features for col in train_preprocessed.hashed_columns}
    n_categories = infer_n_categories(x_train, fixed=fixed_categories)
    class_labels = sorted(split.train[split.target_col].unique().tolist())

    nb_config = NaiveBayesConfig(alpha=0.01)
    local_models = []
    for client_frame in processed_partitions:
        x_client, y_client = split_xy(client_frame, split.target_col)
        local_models.append(
            fit_categorical_nb_counts(
                x_client,
                y_client,
                alpha=nb_config.alpha,
                class_labels=class_labels,
                n_categories=n_categories,
            )
        )

    dirsign_config = DirSignConfig(eta=0.03, max_rounds=60, convergence_threshold=1e-7)
    aggregation = aggregate_dirsign(local_models, dirsign_config)
    y_pred = aggregation.model.predict(x_test)
    result = evaluate_predictions(y_test, y_pred, class_names=split.class_names)

    save_dataframe(aggregation.history, run_dir / "tables" / "dirsign_history.csv")
    plot_dirsign_convergence(aggregation.history)
    save_current_figure(run_dir / "figures" / "dirsign_convergence.png")
    plot_confusion_matrix(result.confusion_matrix, title="DirSign smoke-test confusion matrix")
    save_current_figure(run_dir / "figures" / "confusion_matrix.png")
    plot_per_class_metric(result.classification_report, metric_col="f1-score")
    save_current_figure(run_dir / "figures" / "per_class_f1.png")

    save_evaluation_run(
        result=result,
        root_dir=output_root,
        dataset_name="synthetic_mixed",
        experiment_name="dirsign_pipeline_saved_run",
        params={
            "seed": seed,
            "partition": partition_config,
            "binning": binning_config,
            "hashing": hashing_config,
            "naive_bayes": nb_config,
            "dirsign": dirsign_config,
            "n_categories": dict(zip(x_train.columns, n_categories)),
            "hashed_columns": train_preprocessed.hashed_columns,
            "binned_columns": train_preprocessed.binned_columns,
        },
        seed=seed,
    )

    save_json(
        {
            "seed": seed,
            "partition": partition_config,
            "binning": binning_config,
            "hashing": hashing_config,
            "naive_bayes": nb_config,
            "dirsign": dirsign_config,
            "n_categories": dict(zip(x_train.columns, n_categories)),
            "hashed_columns": train_preprocessed.hashed_columns,
            "binned_columns": train_preprocessed.binned_columns,
            "client_sizes": partition_summary.client_sizes.to_dict(orient="records"),
        },
        run_dir / "params" / "complete_run_params.json",
    )


if __name__ == "__main__":
    main()

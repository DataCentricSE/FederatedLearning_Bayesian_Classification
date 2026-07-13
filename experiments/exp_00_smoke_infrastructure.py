from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.datasets import make_classification
from sklearn.naive_bayes import CategoricalNB
from sklearn.preprocessing import KBinsDiscretizer

from nbfl.config import DatasetConfig, PartitionConfig, SplitConfig
from nbfl.datasets import load_csv_dataset, make_train_validation_test_split, split_xy
from nbfl.evaluation import evaluate_classifier
from nbfl.io import save_dataframe
from nbfl.partitioning import partition_clients, summarize_partitions
from nbfl.plotting import plot_client_class_heatmap, save_current_figure
from nbfl.reporting import save_evaluation_run


def main() -> None:
    root = Path("outputs/smoke")
    root.mkdir(parents=True, exist_ok=True)
    csv_path = root / "synthetic.csv"

    x, y = make_classification(
        n_samples=500,
        n_features=8,
        n_informative=5,
        n_redundant=1,
        n_classes=3,
        random_state=42,
    )
    frame = pd.DataFrame(x, columns=[f"x{i}" for i in range(x.shape[1])])
    frame["target"] = y
    frame.to_csv(csv_path, index=False)

    dataset = load_csv_dataset(DatasetConfig(name="synthetic", path=csv_path, target_col="target"))
    split = make_train_validation_test_split(dataset, SplitConfig(test_size=0.2, validation_size=0.2))

    partitions = partition_clients(
        split.train,
        target_col=split.target_col,
        config=PartitionConfig(n_clients=4, mode="dirichlet", dirichlet_alpha=0.8),
    )
    summary = summarize_partitions(partitions, split.target_col, split.class_names)
    save_dataframe(summary.class_counts, root / "client_class_counts.csv", index=True)
    plot_client_class_heatmap(summary.class_counts, title="Smoke-test client class counts")
    save_current_figure(root / "client_class_counts.png")

    x_train, y_train = split_xy(split.train, split.target_col)
    x_test, y_test = split_xy(split.test, split.target_col)

    discretizer = KBinsDiscretizer(
        n_bins=8,
        encode="ordinal",
        strategy="quantile",
        quantile_method="averaged_inverted_cdf",
    )
    x_train_d = pd.DataFrame(discretizer.fit_transform(x_train).astype(int), columns=x_train.columns)
    x_test_d = pd.DataFrame(discretizer.transform(x_test).astype(int), columns=x_test.columns)

    model = CategoricalNB(alpha=0.01)
    model.fit(x_train_d, y_train)
    result = evaluate_classifier(model, x_test_d, y_test, split.class_names)

    save_evaluation_run(
        result=result,
        root_dir=root,
        dataset_name="synthetic",
        experiment_name="smoke_categorical_nb",
        params={"n_bins": 8, "alpha": 0.01, "partition_mode": "dirichlet"},
        seed=42,
    )


if __name__ == "__main__":
    main()

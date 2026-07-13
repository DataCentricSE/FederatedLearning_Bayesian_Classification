from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from nbfl.data_registry import DATASET_REGISTRY, download_dataset, get_dataset_config
from nbfl.datasets import load_csv_dataset
from nbfl.eda import EDAConfig, run_dataset_eda
from nbfl.io import ensure_dir, save_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Dataset-level exploratory analysis for FLNB experiments.")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-root", type=Path, default=Path("outputs/eda"))
    parser.add_argument("--dataset", type=str, default="all", help="Dataset name or 'all'.")
    parser.add_argument("--download-missing", action="store_true")
    parser.add_argument("--include-kaggle", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-rows", type=int, default=None, help="Optional development limit for quick EDA tests.")
    parser.add_argument("--top-numeric", type=int, default=6)
    parser.add_argument("--top-categorical", type=int, default=4)
    parser.add_argument("--max-corr-features", type=int, default=16)
    return parser.parse_args()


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

    run_dir = args.output_root / name
    ensure_dir(run_dir)
    summary = run_dataset_eda(
        frame=frame,
        target_col=bundle.target_col,
        output_dir=run_dir,
        dataset_name=name,
        class_names=bundle.class_names,
        config=EDAConfig(
            top_numeric=args.top_numeric,
            top_categorical=args.top_categorical,
            max_corr_features=args.max_corr_features,
            random_state=args.seed,
        ),
    )
    return {"dataset": name, "status": "OK", **summary}


def main() -> None:
    args = parse_args()
    ensure_dir(args.output_root)
    dataset_names = list(DATASET_REGISTRY) if args.dataset == "all" else [args.dataset]
    summary = [run_dataset(name, args) for name in dataset_names]
    save_json(summary, args.output_root / "eda_run_summary.json")
    print(pd.DataFrame(summary).to_string(index=False))


if __name__ == "__main__":
    main()

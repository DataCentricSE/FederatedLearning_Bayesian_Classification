from __future__ import annotations

import argparse
from pathlib import Path

from nbfl.data_registry import download_all, download_dataset, registry_as_frame, save_registry
from nbfl.io import ensure_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download or register datasets used in the NBFL experiments.")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--dataset", type=str, default="all", help="Dataset name or 'all'.")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--include-kaggle", action="store_true", help="Attempt Kaggle-hosted datasets as well.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ensure_dir(args.data_dir)
    save_registry(args.data_dir)
    registry = registry_as_frame()
    print("\nRegistered datasets:")
    print(registry[["name", "display_name", "source_type", "primary_url", "requires_kaggle"]].to_string(index=False))

    if args.dataset == "all":
        report = download_all(args.data_dir, overwrite=args.overwrite, include_kaggle=args.include_kaggle)
    else:
        path = download_dataset(args.dataset, args.data_dir, overwrite=args.overwrite)
        report = {args.dataset: str(path)}

    print("\nDownload report:")
    for name, status in report.items():
        print(f"- {name}: {status}")


if __name__ == "__main__":
    main()

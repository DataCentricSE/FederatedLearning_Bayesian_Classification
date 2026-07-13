from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd

from .config import PartitionConfig


@dataclass(frozen=True)
class ClientPartition:
    client_id: int
    data: pd.DataFrame


@dataclass(frozen=True)
class PartitionSummary:
    client_sizes: pd.DataFrame
    class_counts: pd.DataFrame
    class_proportions: pd.DataFrame


def partition_clients(
    frame: pd.DataFrame,
    target_col: str,
    config: PartitionConfig,
    client_id_col: str | None = None,
) -> list[ClientPartition]:
    if config.mode == "id":
        return partition_by_id(frame, config.n_clients, client_id_col, config.random_state)
    if config.mode == "dirichlet":
        return partition_dirichlet(
            frame,
            target_col=target_col,
            n_clients=config.n_clients,
            alpha=config.dirichlet_alpha,
            min_client_size=config.min_client_size,
            random_state=config.random_state,
            client_id_col=client_id_col,
        )
    return partition_random(frame, config.n_clients, config.random_state, client_id_col)


def partition_random(
    frame: pd.DataFrame,
    n_clients: int,
    random_state: int,
    client_id_col: str | None = None,
) -> list[ClientPartition]:
    shuffled = frame.sample(frac=1.0, random_state=random_state).reset_index(drop=True)
    index_chunks = np.array_split(np.arange(len(shuffled)), n_clients)
    return [
        ClientPartition(i, _drop_client_id(shuffled.iloc[idx].copy(), client_id_col).reset_index(drop=True))
        for i, idx in enumerate(index_chunks)
    ]


def partition_by_id(
    frame: pd.DataFrame,
    n_clients: int,
    client_id_col: str | None,
    random_state: int,
) -> list[ClientPartition]:
    if not client_id_col or client_id_col not in frame.columns:
        raise ValueError("client_id_col must be provided and present in the frame for id-based partitioning.")

    rng = np.random.default_rng(random_state)
    ids = frame[client_id_col].dropna().unique()
    rng.shuffle(ids)
    chunks = np.array_split(ids, min(n_clients, len(ids)))
    partitions = []
    for i, ids_chunk in enumerate(chunks):
        part = frame[frame[client_id_col].isin(ids_chunk)].copy()
        partitions.append(ClientPartition(i, _drop_client_id(part, client_id_col).reset_index(drop=True)))
    return partitions


def partition_dirichlet(
    frame: pd.DataFrame,
    target_col: str,
    n_clients: int,
    alpha: float,
    min_client_size: int,
    random_state: int,
    client_id_col: str | None = None,
    max_retries: int = 100,
) -> list[ClientPartition]:
    rng = np.random.default_rng(random_state)
    y = frame[target_col].to_numpy()
    classes = np.sort(np.unique(y))
    n = len(frame)

    for _ in range(max_retries):
        idx_batches: list[list[int]] = [[] for _ in range(n_clients)]
        for cls in classes:
            idx = np.where(y == cls)[0]
            rng.shuffle(idx)
            proportions = rng.dirichlet(np.repeat(alpha, n_clients))
            proportions = np.array([p * (len(batch) < n / n_clients) for p, batch in zip(proportions, idx_batches)])
            if proportions.sum() == 0:
                proportions = np.repeat(1 / n_clients, n_clients)
            else:
                proportions = proportions / proportions.sum()
            split_points = (np.cumsum(proportions) * len(idx)).astype(int)[:-1]
            for client_idx, split in enumerate(np.split(idx, split_points)):
                idx_batches[client_idx].extend(split.tolist())

        if min(len(batch) for batch in idx_batches) >= min_client_size:
            return [
                ClientPartition(i, _drop_client_id(frame.iloc[batch].copy(), client_id_col).reset_index(drop=True))
                for i, batch in enumerate(idx_batches)
            ]

    raise RuntimeError("Could not create a Dirichlet partition satisfying min_client_size.")


def summarize_partitions(
    partitions: list[ClientPartition],
    target_col: str,
    class_names: list[str] | None = None,
) -> PartitionSummary:
    records = []
    for part in partitions:
        counts = part.data[target_col].value_counts().sort_index()
        for cls, count in counts.items():
            label = class_names[int(cls)] if class_names and int(cls) < len(class_names) else str(cls)
            records.append({"client_id": part.client_id, "class": label, "count": int(count)})

    counts_df = pd.DataFrame(records)
    if counts_df.empty:
        class_counts = pd.DataFrame()
    else:
        class_counts = counts_df.pivot_table(index="client_id", columns="class", values="count", fill_value=0, aggfunc="sum")
        class_counts = class_counts.astype(int)

    sizes = pd.DataFrame(
        {"client_id": [p.client_id for p in partitions], "n_samples": [len(p.data) for p in partitions]}
    )
    class_proportions = class_counts.div(class_counts.sum(axis=1).replace(0, np.nan), axis=0).fillna(0)
    return PartitionSummary(sizes, class_counts, class_proportions)


def _drop_client_id(frame: pd.DataFrame, client_id_col: str | None) -> pd.DataFrame:
    if client_id_col and client_id_col in frame.columns:
        return frame.drop(columns=[client_id_col])
    return frame

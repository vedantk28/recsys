"""
src/model/dataset.py
────────────────────
PyTorch Dataset wrappers for the preprocessed parquet files.

Two datasets:
  InteractionDataset — for training, loads (user_idx, movie_idx, label) triples
  EvalDataset        — for HR@K / NDCG@K evaluation, groups by user

Why parquet?  Parquet is columnar, compressed, and fast to load into pandas.
For a 1M-row dataset the difference vs CSV is ~5× read time and ~4× disk size.
In a production pipeline you'd use Apache Iceberg or Delta Lake instead, but
parquet is the right habit to build.
"""

import torch
from torch.utils.data import Dataset
import pandas as pd
import numpy as np
from pathlib import Path


class InteractionDataset(Dataset):
    """
    Loads pre-processed interaction data (with negative samples).

    Each item is a dict with:
        user_idx  : int tensor
        item_idx  : int tensor
        label     : float tensor (1.0 for positive, 0.0 for negative)

    Args:
        path: path to a .parquet file produced by scripts/preprocess.py
    """

    def __init__(self, path: str | Path):
        df = pd.read_parquet(path)

        # Store as numpy arrays for fast random access.
        # Pandas DataFrames are slow to index element-by-element because
        # of dtype checking overhead.  Numpy arrays bypass that.
        self.user_idxs = df["user_idx"].to_numpy(dtype=np.int64)
        self.item_idxs = df["movie_idx"].to_numpy(dtype=np.int64)
        self.labels    = df["label"].to_numpy(dtype=np.float32)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> dict:
        return {
            "user_idx": torch.tensor(self.user_idxs[idx], dtype=torch.long),
            "item_idx": torch.tensor(self.item_idxs[idx], dtype=torch.long),
            "label":    torch.tensor(self.labels[idx],    dtype=torch.float32),
        }


class EvalDataset(Dataset):
    """
    For retrieval evaluation (HR@K, NDCG@K).

    Groups positive interactions by user.  Each item is a tuple:
        (user_idx, list_of_positive_item_idxs)

    At evaluation time we:
      1. Get the user's embedding.
      2. Search the full item index for the top-K nearest items.
      3. Check how many of the user's positives appear in the top-K.
      4. Compute HR@K and NDCG@K.

    This is retrieval evaluation — the standard way to evaluate
    recommendation systems in industry (not AUC or accuracy on
    binary labels, which don't reflect real-world ranking quality).
    """

    def __init__(self, path: str | Path):
        df = pd.read_parquet(path)
        # Group positive items per user
        grouped = (
            df[df["label"] == 1]
            .groupby("user_idx")["movie_idx"]
            .apply(list)
            .reset_index()
        )
        self.user_idxs    = grouped["user_idx"].tolist()
        self.pos_item_lists = grouped["movie_idx"].tolist()

    def __len__(self) -> int:
        return len(self.user_idxs)

    def __getitem__(self, idx: int):
        return self.user_idxs[idx], self.pos_item_lists[idx]
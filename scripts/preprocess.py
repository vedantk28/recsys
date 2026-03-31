"""
scripts/preprocess.py
──────────────────────
Turns raw MovieLens 1M files into clean, model-ready parquet files.

Key design decisions (each one matters for correctness):

1. TEMPORAL SPLIT — not random
   We split train / val / test by timestamp. This prevents data leakage:
   in a real system you can't use future interactions to predict the past.
   Many tutorial notebooks get this wrong and report inflated metrics.

2. BINARISATION at rating ≥ 4
   We convert 1-5 ratings to binary {0, 1}. The model learns "would this
   user interact with this item", not "how many stars would they give".

3. CONTIGUOUS IDs
   Raw user_id and movie_id have gaps. We remap them to 0-indexed
   contiguous integers. This is required for embedding layers (nn.Embedding
   uses the ID directly as an index into a weight matrix).

4. NEGATIVE SAMPLING stored at preprocessing time
   For each positive (user, item) pair in training we sample K random items
   the user has NOT rated. These become the negatives used in contrastive
   loss. We do this once and save it — don't regenerate every epoch.

5. SAMPLED EVALUATION (standard protocol)
   For val and test we pair each positive with 99 random negatives.
   HR@10 is measured over 100 candidates, not the full 3706-item corpus.
   This matches the standard ML-1M benchmark protocol in the literature.

Run:  python scripts/preprocess.py
"""

import pandas as pd
import numpy as np
from pathlib import Path
import json
from tqdm import tqdm

RAW_DIR  = Path("data/raw/ml-1m")
PROC_DIR = Path("data/processed")
PROC_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_SEED         = 42
NEG_SAMPLES_PER_POS = 4    # 4 negatives per positive (industry standard ratio)
EVAL_NEGATIVES      = 99   # 99 negatives + 1 positive = 100 candidates at eval


# ─── Helpers ──────────────────────────────────────────────────────

def load_raw():
    ratings = pd.read_csv(
        RAW_DIR / "ratings.dat", sep="::", engine="python",
        names=["user_id", "movie_id", "rating", "timestamp"],
        encoding="latin-1"
    )
    movies = pd.read_csv(
        RAW_DIR / "movies.dat", sep="::", engine="python",
        names=["movie_id", "title", "genres"],
        encoding="latin-1"
    )
    users = pd.read_csv(
        RAW_DIR / "users.dat", sep="::", engine="python",
        names=["user_id", "gender", "age", "occupation", "zip_code"],
        encoding="latin-1"
    )
    return ratings, movies, users


def build_id_maps(ratings):
    """
    Build user_id → new_user_id and movie_id → new_movie_id mappings.
    Returns two dicts and the updated dataframe.

    Why contiguous IDs?  nn.Embedding(num_embeddings, dim) creates a
    weight matrix of shape [num_embeddings, dim].  When you do a forward
    pass with input tensor [3, 0, 7], PyTorch directly indexes rows 3, 0,
    and 7.  If your IDs have gaps (e.g. movie_id jumps from 3 to 10),
    you'd need to allocate a matrix big enough for max_id, wasting memory
    and risking index-out-of-bounds errors.  Contiguous mapping prevents both.
    """
    unique_users  = sorted(ratings["user_id"].unique())
    unique_movies = sorted(ratings["movie_id"].unique())

    user_map  = {uid: idx for idx, uid in enumerate(unique_users)}
    movie_map = {mid: idx for idx, mid in enumerate(unique_movies)}

    ratings = ratings.copy()
    ratings["user_idx"]  = ratings["user_id"].map(user_map)
    ratings["movie_idx"] = ratings["movie_id"].map(movie_map)

    print(f"  Users : {len(user_map):,}  (IDs 0 – {len(user_map)-1})")
    print(f"  Movies: {len(movie_map):,}  (IDs 0 – {len(movie_map)-1})")
    return ratings, user_map, movie_map


def temporal_split(ratings):
    """
    Sort by timestamp, then split 80 / 10 / 10 per user.

    Concretely: for each user, sort their ratings by time and put the
    oldest 80% in train, next 10% in val, newest 10% in test.
    This ensures every user appears in train (no cold-start in val/test)
    while still respecting temporal ordering.
    """
    ratings = ratings.sort_values(["user_idx", "timestamp"])

    train_rows, val_rows, test_rows = [], [], []

    for _, group in tqdm(ratings.groupby("user_idx"),
                         desc="  Splitting by user"):
        n = len(group)
        if n < 5:
            # Users with fewer than 5 ratings go entirely into train.
            # We can't meaningfully test on 1 interaction.
            train_rows.append(group)
            continue
        n_train = int(n * 0.8)
        n_val   = int(n * 0.1)
        train_rows.append(group.iloc[:n_train])
        val_rows.append(group.iloc[n_train : n_train + n_val])
        test_rows.append(group.iloc[n_train + n_val :])

    train = pd.concat(train_rows).reset_index(drop=True)
    val   = pd.concat(val_rows).reset_index(drop=True)
    test  = pd.concat(test_rows).reset_index(drop=True)

    return train, val, test


def binarise(df, threshold=4):
    """Rating ≥ threshold → label 1, else 0."""
    df = df.copy()
    df["label"] = (df["rating"] >= threshold).astype(int)
    return df


def sample_negatives(df, n_items, neg_per_pos=4, seed=42):
    """
    For each positive (user, item) pair in df, sample neg_per_pos random
    items the user has NOT rated. Saved once — not regenerated each epoch.
    """
    rng       = np.random.default_rng(seed)
    all_items = np.arange(n_items)

    # Build a lookup: user → set of all items they have rated
    user_pos_items = (
        df.groupby("user_idx")["movie_idx"].apply(set).to_dict()
    )

    pos_df        = df[df["label"] == 1][["user_idx", "movie_idx"]].copy()
    pos_df["label"] = 1

    neg_records = []
    for user_idx, pos_items in tqdm(user_pos_items.items(),
                                    desc="  Sampling negatives"):
        pos_array    = np.array(list(pos_items))
        n_neg_needed = len(pos_array) * neg_per_pos

        mask            = np.ones(n_items, dtype=bool)
        mask[pos_array] = False
        candidates      = all_items[mask]

        if len(candidates) < n_neg_needed:
            sampled = candidates
        else:
            sampled = rng.choice(candidates, size=n_neg_needed, replace=False)

        for item in sampled:
            neg_records.append({
                "user_idx": user_idx,
                "movie_idx": item,
                "label": 0,
            })

    neg_df   = pd.DataFrame(neg_records)
    combined = pd.concat([pos_df, neg_df], ignore_index=True)
    combined = combined.sample(frac=1, random_state=seed).reset_index(drop=True)
    return combined


def build_sampled_eval(split_raw, all_rated, n_items,
                        n_negatives=99, seed=42):
    """
    Standard ML-1M evaluation protocol.

    For each positive (user, item) pair in split_raw, sample n_negatives
    random items that the user has NOT rated anywhere (train + val + test).
    Evaluation ranks 1 positive against 99 negatives — 100 candidates total.

    Parameters
    ----------
    split_raw  : DataFrame with columns [user_idx, movie_idx, label]
                 Only positive rows are used (label == 1).
    all_rated  : dict  user_idx → set of ALL rated item indices
                 Used as the exclusion set so negatives are truly unseen.
    n_items    : total number of items
    n_negatives: negatives per positive (default 99 → 100 candidates total)
    seed       : random seed

    Returns
    -------
    DataFrame with columns:
        user_idx  : int
        pos_item  : int   the ground-truth positive item
        neg_items : list  list of n_negatives negative item indices
    """
    rng = np.random.default_rng(seed)

    pos_rows = (
        split_raw[split_raw["label"] == 1][["user_idx", "movie_idx"]]
        .reset_index(drop=True)
    )

    records = []
    for _, row in tqdm(pos_rows.iterrows(), total=len(pos_rows),
                       desc="  Building sampled eval"):
        uid      = int(row["user_idx"])
        pos_item = int(row["movie_idx"])

        # Exclude everything the user has ever interacted with
        seen      = all_rated.get(uid, set())
        neg_pool  = np.array([i for i in range(n_items) if i not in seen],
                              dtype=np.int64)

        n_sample = min(n_negatives, len(neg_pool))
        negs     = rng.choice(neg_pool, size=n_sample, replace=False)

        records.append({
            "user_idx":  uid,
            "pos_item":  pos_item,
            "neg_items": negs.tolist(),
        })

    return pd.DataFrame(records)


# ─── Main ─────────────────────────────────────────────────────────

def main():
    print("\n[1/7] Loading raw data...")
    ratings, movies, users = load_raw()
    print(f"  Loaded {len(ratings):,} ratings")

    print("\n[2/7] Building ID maps...")
    ratings, user_map, movie_map = build_id_maps(ratings)

    print("\n[3/7] Binarising ratings (≥4 → positive)...")
    ratings = binarise(ratings)
    n_pos = ratings["label"].sum()
    print(f"  Positives: {n_pos:,} / {len(ratings):,} "
          f"({n_pos/len(ratings)*100:.1f}%)")

    print("\n[4/7] Temporal train/val/test split...")
    train_raw, val_raw, test_raw = temporal_split(ratings)
    print(f"  Train: {len(train_raw):,}  Val: {len(val_raw):,}  "
          f"Test: {len(test_raw):,}")

    n_users = len(user_map)
    n_items = len(movie_map)

    print("\n[5/7] Sampling negatives for train set...")
    train = sample_negatives(
        train_raw, n_items,
        neg_per_pos=NEG_SAMPLES_PER_POS,
        seed=RANDOM_SEED,
    )
    print(f"  Train after negatives: {len(train):,} rows "
          f"({train['label'].sum():,} pos, "
          f"{(train['label']==0).sum():,} neg)")

    # Full set of rated items per user (across all splits) —
    # used as exclusion set when sampling eval negatives so we
    # never accidentally give the model a "negative" it actually liked.
    all_rated = (
        ratings.groupby("user_idx")["movie_idx"].apply(set).to_dict()
    )

    print("\n[6/7] Building sampled val / test sets "
          f"(1 pos + {EVAL_NEGATIVES} neg per positive)...")
    val_sampled  = build_sampled_eval(
        val_raw,  all_rated, n_items,
        n_negatives=EVAL_NEGATIVES, seed=RANDOM_SEED,
    )
    test_sampled = build_sampled_eval(
        test_raw, all_rated, n_items,
        n_negatives=EVAL_NEGATIVES, seed=RANDOM_SEED + 1,
    )
    print(f"  val_sampled : {len(val_sampled):,} rows")
    print(f"  test_sampled: {len(test_sampled):,} rows")

    # Also keep the raw positive-only val/test for full-corpus eval
    val  = val_raw[val_raw["label"]  == 1][["user_idx", "movie_idx", "label"]]
    test = test_raw[test_raw["label"] == 1][["user_idx", "movie_idx", "label"]]

    print("\n[7/7] Saving processed files...")
    train.to_parquet(       PROC_DIR / "train.parquet",        index=False)
    val.to_parquet(         PROC_DIR / "val.parquet",          index=False)
    test.to_parquet(        PROC_DIR / "test.parquet",         index=False)
    val_sampled.to_parquet( PROC_DIR / "val_sampled.parquet",  index=False)
    test_sampled.to_parquet(PROC_DIR / "test_sampled.parquet", index=False)

    with open(PROC_DIR / "user_map.json",  "w") as f:
        json.dump({str(k): v for k, v in user_map.items()},  f)
    with open(PROC_DIR / "movie_map.json", "w") as f:
        json.dump({str(k): v for k, v in movie_map.items()}, f)

    meta = {
        "n_users":       n_users,
        "n_items":       n_items,
        "neg_per_pos":   NEG_SAMPLES_PER_POS,
        "eval_negatives": EVAL_NEGATIVES,
    }
    with open(PROC_DIR / "meta.json", "w") as f:
        json.dump(meta, f, indent=2)

    print(f"\n✅  Done.")
    print(f"  train.parquet        — {len(train):,} rows")
    print(f"  val.parquet          — {len(val):,} rows  (full corpus eval)")
    print(f"  test.parquet         — {len(test):,} rows  (full corpus eval)")
    print(f"  val_sampled.parquet  — {len(val_sampled):,} rows  (sampled eval)")
    print(f"  test_sampled.parquet — {len(test_sampled):,} rows  (sampled eval)")
    print(f"  meta.json            — n_users={n_users}, n_items={n_items}")
    print(f"\nNext: python scripts/train.py")


if __name__ == "__main__":
    main()
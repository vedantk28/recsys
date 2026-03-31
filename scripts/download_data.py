"""
scripts/download_data.py
────────────────────────
Downloads MovieLens 1M, unzips it into data/raw/, then prints a
thorough exploration so you understand exactly what you're working with
before touching the model.

Run:  python scripts/download_data.py
"""

import os
import zipfile
import urllib.request
import pandas as pd
import numpy as np
from pathlib import Path

RAW_DIR = Path("data/raw")
RAW_DIR.mkdir(parents=True, exist_ok=True)

ML1M_URL = "https://files.grouplens.org/datasets/movielens/ml-1m.zip"
ZIP_PATH  = RAW_DIR / "ml-1m.zip"
ML1M_DIR  = RAW_DIR / "ml-1m"


# ─── 1. Download ──────────────────────────────────────────────────
def download():
    if ML1M_DIR.exists():
        print("✅  Already downloaded, skipping.")
        return
    print("⬇️   Downloading MovieLens 1M (~6 MB)...")
    urllib.request.urlretrieve(ML1M_URL, ZIP_PATH)
    with zipfile.ZipFile(ZIP_PATH, "r") as z:
        z.extractall(RAW_DIR)
    print("✅  Unzipped to", ML1M_DIR)


# ─── 2. Load ──────────────────────────────────────────────────────
def load_data():
    # MovieLens 1M uses '::' as separator and latin-1 encoding
    ratings = pd.read_csv(
        ML1M_DIR / "ratings.dat",
        sep="::",
        engine="python",
        names=["user_id", "movie_id", "rating", "timestamp"],
        encoding="latin-1",
    )
    movies = pd.read_csv(
        ML1M_DIR / "movies.dat",
        sep="::",
        engine="python",
        names=["movie_id", "title", "genres"],
        encoding="latin-1",
    )
    users = pd.read_csv(
        ML1M_DIR / "users.dat",
        sep="::",
        engine="python",
        names=["user_id", "gender", "age", "occupation", "zip_code"],
        encoding="latin-1",
    )
    return ratings, movies, users


# ─── 3. Explore ───────────────────────────────────────────────────
def explore(ratings, movies, users):
    print("\n" + "="*60)
    print("MOVIELENS 1M  — DATA EXPLORATION")
    print("="*60)

    print(f"\n📊 Ratings   : {len(ratings):,} rows")
    print(f"👤 Users     : {len(users):,} rows")
    print(f"🎬 Movies    : {len(movies):,} rows")

    print("\n── Ratings sample ──────────────────────────────────────")
    print(ratings.head(5).to_string(index=False))
    print("\nDTypes:", dict(ratings.dtypes))

    print("\n── Rating distribution ─────────────────────────────────")
    print(ratings["rating"].value_counts().sort_index().to_string())
    # Ratings are 1-5 integers. For our model we'll treat ≥4 as a
    # "positive" interaction. This is a standard binarisation.
    pos = (ratings["rating"] >= 4).sum()
    print(f"\nPositive interactions (rating ≥ 4): {pos:,}  "
          f"({pos/len(ratings)*100:.1f}%)")

    print("\n── Sparsity ────────────────────────────────────────────")
    n_users  = ratings["user_id"].nunique()
    n_movies = ratings["movie_id"].nunique()
    n_pairs  = n_users * n_movies
    density  = len(ratings) / n_pairs * 100
    print(f"Users × Movies = {n_users:,} × {n_movies:,} = {n_pairs:,} possible pairs")
    print(f"Observed interactions: {len(ratings):,}  ({density:.2f}% density)")
    # Why this matters: the matrix is 95.8% empty. This is why
    # collaborative filtering alone struggles at scale — the two-tower
    # model learns a dense embedding that generalises across this sparsity.

    print("\n── Ratings per user ────────────────────────────────────")
    rpu = ratings.groupby("user_id").size()
    print(rpu.describe().to_string())

    print("\n── Ratings per movie ───────────────────────────────────")
    rpm = ratings.groupby("movie_id").size()
    print(rpm.describe().to_string())

    print("\n── Users sample ────────────────────────────────────────")
    print(users.head(5).to_string(index=False))
    print("\nGender:    ", dict(users["gender"].value_counts()))
    print("Age groups:", dict(users["age"].value_counts().sort_index()))
    # Age codes: 1=Under 18, 18=18-24, 25=25-34, 35=35-44,
    #            45=45-49, 50=50-55, 56=56+

    print("\n── Movies sample ───────────────────────────────────────")
    print(movies.head(5).to_string(index=False))
    all_genres = set(g for gs in movies["genres"].str.split("|") for g in gs)
    print(f"\nUnique genres ({len(all_genres)}): {sorted(all_genres)}")

    print("\n✅  Exploration complete. Data looks good.")
    print("    Next: run  python scripts/preprocess.py")


if __name__ == "__main__":
    download()
    ratings, movies, users = load_data()
    explore(ratings, movies, users)
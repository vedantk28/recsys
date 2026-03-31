"""
scripts/run_ab_test.py
───────────────────────
Simulates a full A/B test between two recommendation strategies:
  Control   : popularity-based recommendations (top-N most rated items)
  Treatment : two-tower model recommendations

Simulates 10,000 user interactions and runs significance test.

Run:  python scripts/run_ab_test.py
"""

import sys, json
import numpy as np
import torch
import faiss
import pandas as pd
from pathlib import Path

sys.path.insert(0, ".")
from src.ab_testing.framework import (
    Experiment, Variant, get_variant,
    record_impression, record_click,
    compute_significance, print_results,
    required_sample_size,
)
from src.model.two_tower import TwoTowerModel

PROC_DIR  = Path("data/processed")
INDEX_DIR = Path("indexes")
CKPT_DIR  = Path("checkpoints")


def load_model_and_index():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with open(PROC_DIR / "meta.json") as f:
        meta = json.load(f)

    uf = pd.read_parquet(PROC_DIR/"user_features.parquet").sort_values("user_idx")
    user_feat = uf[["gender_idx","age_idx","occ_idx"]].to_numpy(dtype=np.int64)
    genre_mat = np.load(PROC_DIR/"item_genre_features.npy")

    ckpt  = torch.load(CKPT_DIR/"best_model.pt", map_location=device)
    args  = ckpt["args"]
    model = TwoTowerModel(
        n_users=ckpt["n_users"], n_items=ckpt["n_items"],
        n_genres=ckpt["n_genres"], n_occs=ckpt["n_occs"],
        hidden_dim=args["hidden_dim"], output_dim=args["output_dim"],
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    index = faiss.read_index(str(INDEX_DIR/"hnsw.index"))
    return model, index, user_feat, genre_mat, meta, device


def get_popular_items(top_k=10):
    """Control: return globally most-rated items."""
    train = pd.read_parquet(PROC_DIR/"train.parquet")
    popular = (train[train["label"]==1]
               .groupby("movie_idx").size()
               .sort_values(ascending=False)
               .head(top_k).index.tolist())
    return popular


@torch.no_grad()
def get_model_recs(user_idx, model, index, user_feat, device, top_k=10):
    uf  = user_feat[user_idx]
    uid = torch.tensor([user_idx], dtype=torch.long, device=device)
    g   = torch.tensor([int(uf[0])], dtype=torch.long, device=device)
    a   = torch.tensor([int(uf[1])], dtype=torch.long, device=device)
    o   = torch.tensor([int(uf[2])], dtype=torch.long, device=device)
    u_vec = model.user_tower(uid, g, a, o).cpu().numpy().astype(np.float32)
    _, indices = index.search(u_vec, top_k)
    return indices[0].tolist()


def main():
    print("Loading model...")
    model, index, user_feat, genre_mat, meta, device = load_model_and_index()
    popular_items = get_popular_items(top_k=10)

    # Load val set as ground truth clicks
    val_df = pd.read_parquet(PROC_DIR/"val.parquet")
    user_positives = val_df[val_df["label"]==1].groupby("user_idx")["movie_idx"].apply(set).to_dict()

    n_users = meta["n_users"]

    # ── Define experiment ─────────────────────────────────────────
    experiment = Experiment(
        name="two_tower_vs_popularity",
        variants=[
            Variant("control",   0.5, "Popularity-based"),
            Variant("treatment", 0.5, "Two-tower model"),
        ],
        min_runtime_h=0,   # 0 for demo; set to 24 in production
    )

    # ── Pre-experiment: sample size calculation ───────────────────
    print("\n📊  Sample size calculation:")
    print("    Baseline CTR assumption: 5%")
    for mde in [0.10, 0.05, 0.02]:
        n = required_sample_size(0.05, mde)
        print(f"    To detect {mde*100:.0f}% relative lift → "
              f"{n:,} users/variant needed")

    # ── Simulate interactions ─────────────────────────────────────
    print("\n🔄  Simulating 10,000 user interactions...")
    rng = np.random.default_rng(42)

    for _ in range(10_000):
        user_idx  = int(rng.integers(0, n_users))
        variant   = get_variant(user_idx, experiment)
        pos_items = user_positives.get(user_idx, set())

        if not pos_items:
            continue

        # Get recommendations for this variant
        if variant == "control":
            recs = popular_items
        else:
            recs = get_model_recs(user_idx, model, index,
                                   user_feat, device, top_k=10)

        record_impression(experiment, variant)

        # Simulate click: did any recommended item match a positive?
        if set(recs) & pos_items:
            record_click(experiment, variant)

    # ── Print raw counts ──────────────────────────────────────────
    print("\n📈  Raw metrics:")
    for v in ["control", "treatment"]:
        imp = experiment.impressions[v]
        clk = experiment.clicks[v]
        ctr = clk/imp if imp > 0 else 0
        print(f"  {v:12s}: {imp:,} impressions, {clk:,} clicks, "
              f"CTR={ctr:.4f}")

    # ── Significance test ─────────────────────────────────────────
    result = compute_significance(experiment, "control", "treatment")
    print_results(result)

    # ── Verdict ───────────────────────────────────────────────────
    if result.significant and result.relative_lift > 0:
        print("\n✅  SHIP IT — treatment is significantly better")
        print(f"   Two-tower model lifts CTR by "
              f"{result.relative_lift*100:+.1f}% (p={result.p_value:.4f})")
    elif result.significant and result.relative_lift < 0:
        print("\n❌  DO NOT SHIP — treatment is significantly worse")
    else:
        print("\n⏳  INCONCLUSIVE — gather more data")
        print(f"   Current MDE: {result.mde*100:.2f}%  "
              f"(need more traffic to detect smaller effects)")


if __name__ == "__main__":
    main()
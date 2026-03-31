"""
scripts/train.py  (v8 — stable convergence)
─────────────────────────────────────────────
Changes vs v7:

1. Early stopping on HR@50 not HR@10
   Val set has 1-3 ground truth items per user. HR@10 variance
   is too high to use as stopping signal. HR@50 is 5x smoother.

2. patience=15, epochs=60
   Model was not converged at epoch 11. Loss still falling.

3. LR 1e-4 → 5e-5, warmup 1 → 2 epochs
   Slower start gives the model more time to explore before
   committing to a direction.

4. Everything else from v7 unchanged
   (temperature=0.2, logQ correction)
"""

import argparse, json, time, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import mlflow
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import pandas as pd
from tqdm import tqdm

from src.model.two_tower import TwoTowerModel
from src.model.metrics   import compute_retrieval_metrics

PROC_DIR = Path("data/processed")
EMB_DIR  = Path("embeddings");  EMB_DIR.mkdir(exist_ok=True)
CKPT_DIR = Path("checkpoints"); CKPT_DIR.mkdir(exist_ok=True)


# ── Loss ──────────────────────────────────────────────────────────

def in_batch_softmax_loss(u_vecs, pos_vecs, item_ids, item_freq,
                           temperature=0.2):
    logits = (u_vecs @ pos_vecs.T) / temperature          # [B, B]
    log_q  = torch.log(item_freq[item_ids] + 1e-8)        # [B]
    logits = logits - log_q.unsqueeze(0)                   # [B, B]
    labels = torch.arange(logits.size(0), device=logits.device)
    return F.cross_entropy(logits, labels)


# ── Dataset ───────────────────────────────────────────────────────

class PairDataset(Dataset):
    def __init__(self, user_idxs, pos_idxs, user_feat, genre_mat):
        self.user_idxs = user_idxs
        self.pos_idxs  = pos_idxs
        self.user_feat = user_feat
        self.genre_mat = genre_mat

    def __len__(self):
        return len(self.user_idxs)

    def __getitem__(self, idx):
        uid = int(self.user_idxs[idx])
        pos = int(self.pos_idxs[idx])
        uf  = self.user_feat[uid]
        return {
            "user_idx":   torch.tensor(uid,        dtype=torch.long),
            "gender_idx": torch.tensor(int(uf[0]), dtype=torch.long),
            "age_idx":    torch.tensor(int(uf[1]), dtype=torch.long),
            "occ_idx":    torch.tensor(int(uf[2]), dtype=torch.long),
            "pos_idx":    torch.tensor(pos,        dtype=torch.long),
            "pos_genre":  torch.tensor(
                              self.genre_mat[pos], dtype=torch.float32),
        }


# ── Feature tables ────────────────────────────────────────────────

def load_features():
    uf = (pd.read_parquet(PROC_DIR / "user_features.parquet")
            .sort_values("user_idx"))
    user_feat = uf[["gender_idx","age_idx","occ_idx"]].to_numpy(dtype=np.int64)
    genre_mat = np.load(PROC_DIR / "item_genre_features.npy")
    return user_feat, genre_mat


# ── Evaluation ────────────────────────────────────────────────────

@torch.no_grad()
def evaluate(model, n_items, genre_mat, user_feat, k, device):
    model.eval()
    val_df  = pd.read_parquet(PROC_DIR / "val_sampled.parquet")
    genre_t = torch.tensor(genre_mat, device=device)
    uf_t    = torch.tensor(user_feat, device=device)

    all_rec, all_rel = [], []

    for _, row in val_df.iterrows():
        uid        = int(row["user_idx"])
        pos_item   = int(row["pos_item"])
        candidates = [pos_item] + list(row["neg_items"])   # 100 items

        cand_t  = torch.tensor(candidates, dtype=torch.long, device=device)
        genre_v = torch.tensor(
                      genre_mat[candidates],
                      dtype=torch.float32, device=device)

        uft   = uf_t[uid]
        u_vec = model.user_tower(
            torch.tensor([uid],   dtype=torch.long, device=device),
            uft[0].unsqueeze(0),
            uft[1].unsqueeze(0),
            uft[2].unsqueeze(0),
        ).cpu()
        i_vecs = model.item_tower(cand_t, genre_v).cpu()
        scores = (u_vec @ i_vecs.T).squeeze(0)

        topk_local = scores.topk(min(k, len(candidates))).indices.tolist()
        all_rec.append([candidates[i] for i in topk_local])
        all_rel.append({pos_item})

    model.train()
    return compute_retrieval_metrics(all_rec, all_rel, k_values=[10, 20, 50])


# ── LR schedule ───────────────────────────────────────────────────

def make_scheduler(optimizer, warmup_epochs, total_epochs, base_lr):
    def lr_lambda(epoch):
        if epoch < warmup_epochs:
            return 0.1 + 0.9 * (epoch / max(warmup_epochs, 1))
        progress = (epoch - warmup_epochs) / max(total_epochs - warmup_epochs, 1)
        return max(0.5 * (1 + np.cos(np.pi * progress)), 1e-6 / base_lr)
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


# ── Args ──────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--hidden_dim",    type=int,   default=256)
    p.add_argument("--output_dim",    type=int,   default=64)
    p.add_argument("--dropout",       type=float, default=0.1)
    p.add_argument("--lr",            type=float, default=5e-5)
    p.add_argument("--temperature",   type=float, default=0.2)
    p.add_argument("--batch_size",    type=int,   default=2048)
    p.add_argument("--epochs",        type=int,   default=60)
    p.add_argument("--warmup_epochs", type=int,   default=2)
    p.add_argument("--patience",      type=int,   default=15)
    p.add_argument("--k_eval",        type=int,   default=10)
    return p.parse_args()


# ── Train ─────────────────────────────────────────────────────────

def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n🖥️   Device: {device}")

    with open(PROC_DIR / "meta.json") as f:
        meta = json.load(f)
    n_users, n_items = meta["n_users"], meta["n_items"]

    user_feat, genre_mat = load_features()
    n_genres = genre_mat.shape[1]
    n_occs   = int(user_feat[:, 2].max()) + 1
    print(f"📦  n_users={n_users}  n_items={n_items}  "
          f"n_genres={n_genres}  n_occs={n_occs}")

    train_raw = pd.read_parquet(PROC_DIR / "train.parquet")
    pos_df    = train_raw[train_raw["label"] == 1].reset_index(drop=True)
    user_idxs = pos_df["user_idx"].to_numpy(dtype=np.int64)
    pos_idxs  = pos_df["movie_idx"].to_numpy(dtype=np.int64)
    print(f"📊  Positives: {len(pos_df):,}  "
          f"(~{args.batch_size - 1} in-batch negatives each)")

    # Precompute item frequency for logQ correction
    item_counts = np.bincount(pos_idxs, minlength=n_items).astype(np.float32)
    item_freq   = torch.tensor(
        item_counts / item_counts.sum(), device=device
    )
    print(f"📈  Item freq — "
          f"max={item_freq.max():.5f}  "
          f"min={item_freq[item_freq>0].min():.7f}")

    train_ds = PairDataset(user_idxs, pos_idxs, user_feat, genre_mat)
    train_dl = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=4,
        pin_memory=True,
        drop_last=True,
    )
    print(f"    Batches/epoch: {len(train_dl):,}")

    model = TwoTowerModel(
        n_users=n_users, n_items=n_items,
        n_genres=n_genres, n_occs=n_occs,
        hidden_dim=args.hidden_dim, output_dim=args.output_dim,
        dropout_p=args.dropout,
    ).to(device)
    print(f"🧠  Parameters: {model.count_parameters():,}")

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=1e-5
    )
    scheduler = make_scheduler(
        optimizer, args.warmup_epochs, args.epochs, args.lr
    )

    mlflow.set_tracking_uri("mlflow_runs")
    mlflow.set_experiment("two-tower-v8-stable")

    best_metric = -1.0   # tracks HR@50 for early stopping
    best_hr10   = -1.0   # tracks HR@10 at best HR@50 epoch
    no_improve  = 0

    with mlflow.start_run(
        run_name=f"v8_lr{args.lr}_t{args.temperature}"
    ):
        mlflow.log_params(vars(args))

        for epoch in range(1, args.epochs + 1):
            model.train()
            total_loss = 0.0
            t0 = time.time()

            for batch in tqdm(
                train_dl, desc=f"Epoch {epoch:02d}", leave=False
            ):
                u   = batch["user_idx"].to(device)
                g   = batch["gender_idx"].to(device)
                a   = batch["age_idx"].to(device)
                o   = batch["occ_idx"].to(device)
                pi  = batch["pos_idx"].to(device)
                pgv = batch["pos_genre"].to(device)

                optimizer.zero_grad()
                u_vec = model.user_tower(u, g, a, o)
                p_vec = model.item_tower(pi, pgv)
                loss  = in_batch_softmax_loss(
                    u_vec, p_vec, pi, item_freq, args.temperature
                )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                total_loss += loss.item()

            avg_loss   = total_loss / len(train_dl)
            current_lr = scheduler.get_last_lr()[0]
            scheduler.step()

            metrics  = evaluate(
                model, n_items, genre_mat, user_feat, args.k_eval, device
            )
            val_hr10 = metrics[f"HR@{args.k_eval}"]
            val_ndcg = metrics[f"NDCG@{args.k_eval}"]
            val_hr20 = metrics["HR@20"]
            val_hr50 = metrics["HR@50"]

            mlflow.log_metrics({
                "train_loss":                 avg_loss,
                f"val_HR_at_{args.k_eval}":   val_hr10,
                f"val_NDCG_at_{args.k_eval}": val_ndcg,
                "val_HR_at_20":               val_hr20,
                "val_HR_at_50":               val_hr50,
                "lr":                         current_lr,
            }, step=epoch)

            # Early stopping driven by HR@50 — far less noisy than HR@10
            flag = "💾" if val_hr50 > best_metric else "  "
            print(
                f"  {flag} Epoch {epoch:02d} | loss={avg_loss:.4f} | "
                f"HR@10={val_hr10:.4f} | NDCG@10={val_ndcg:.4f} | "
                f"HR@20={val_hr20:.4f} | HR@50={val_hr50:.4f} | "
                f"lr={current_lr:.6f} | {time.time()-t0:.1f}s"
            )

            if val_hr50 > best_metric:
                best_metric = val_hr50
                best_hr10   = val_hr10
                no_improve  = 0
                torch.save({
                    "epoch":            epoch,
                    "model_state_dict": model.state_dict(),
                    "val_hr10":         val_hr10,
                    "val_hr50":         val_hr50,
                    "val_ndcg":         val_ndcg,
                    "args":             vars(args),
                    "n_users":          n_users,
                    "n_items":          n_items,
                    "n_genres":         n_genres,
                    "n_occs":           n_occs,
                }, CKPT_DIR / "best_model.pt")
            else:
                no_improve += 1
                if no_improve >= args.patience:
                    print(f"\n⏹️  Early stopping at epoch {epoch}")
                    break

        mlflow.log_metrics({
            "best_val_HR_at_50": best_metric,
            "best_val_HR_at_10": best_hr10,
        })
        print(f"\n✅  Best HR@50 = {best_metric:.4f}  "
              f"HR@10 at that epoch = {best_hr10:.4f}")

    # ── Export embeddings ─────────────────────────────────────────
    print("\n📤  Exporting embeddings...")
    ckpt = torch.load(CKPT_DIR / "best_model.pt", map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    genre_t = torch.tensor(genre_mat, device=device)
    uf_t    = torch.tensor(user_feat, device=device)

    with torch.no_grad():
        item_vecs = []
        for s in tqdm(range(0, n_items, 512), desc="  Item embeddings"):
            e = min(s + 512, n_items)
            item_vecs.append(
                model.item_tower(
                    torch.arange(s, e, device=device),
                    genre_t[s:e]
                ).cpu().numpy()
            )
        np.save(EMB_DIR / "item_embeddings.npy", np.vstack(item_vecs))

        user_vecs = []
        for s in tqdm(range(0, n_users, 512), desc="  User embeddings"):
            e   = min(s + 512, n_users)
            uid = torch.arange(s, e, device=device)
            ufs = uf_t[s:e]
            user_vecs.append(
                model.user_tower(
                    uid, ufs[:, 0], ufs[:, 1], ufs[:, 2]
                ).cpu().numpy()
            )
        np.save(EMB_DIR / "user_embeddings.npy", np.vstack(user_vecs))

    ie = np.load(EMB_DIR / "item_embeddings.npy")
    ue = np.load(EMB_DIR / "user_embeddings.npy")
    print(f"  item_embeddings.npy : {ie.shape}  std={ie.std():.4f}")
    print(f"  user_embeddings.npy : {ue.shape}  std={ue.std():.4f}")
    print("\n✅  Phase 2 complete. Run: python scripts/build_index.py")


if __name__ == "__main__":
    train(parse_args())
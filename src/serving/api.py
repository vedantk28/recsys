"""
src/serving/api.py
───────────────────
FastAPI recommendation serving endpoint.

Architecture:
  POST /recommend  →  load user features
                   →  run user tower (PyTorch)
                   →  FAISS HNSW search top-K
                   →  return ranked item IDs + scores

Latency budget (target <30ms p99):
  Feature lookup  :  ~1ms   (in-memory dict, Redis in production)
  User tower      :  ~3ms   (single forward pass, CPU)
  FAISS search    :  ~0.1ms (HNSW index)
  Overhead        :  ~2ms
  Total           :  ~6ms   well within budget

Run:
  uvicorn src.serving.api:app --reload --port 8000

Test:
  curl -X POST http://localhost:8000/recommend \
       -H "Content-Type: application/json" \
       -d '{"user_id": 1, "top_k": 10}'
"""

import time, json, sys
import numpy as np
import torch
import faiss
import pandas as pd
from pathlib import Path
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from src.model.two_tower import TwoTowerModel

PROC_DIR  = Path("data/processed")
INDEX_DIR = Path("indexes")
CKPT_DIR  = Path("checkpoints")

app = FastAPI(title="RecSys API", version="1.0")


class ModelStore:
    model        = None
    index        = None
    user_feat    = None
    genre_mat    = None
    user_map     = None
    idx_to_movie = None
    n_items      = 0
    device       = None

store = ModelStore()


@app.on_event("startup")
def load_model():
    print("Loading model and index...")
    t0 = time.time()
    store.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    with open(PROC_DIR / "meta.json") as f:
        meta = json.load(f)
    store.n_items = meta["n_items"]

    with open(PROC_DIR / "user_map.json") as f:
        store.user_map = {int(k): v for k, v in json.load(f).items()}
    with open(PROC_DIR / "movie_map.json") as f:
        raw = {int(k): v for k, v in json.load(f).items()}
        store.idx_to_movie = {v: k for k, v in raw.items()}

    uf = pd.read_parquet(PROC_DIR / "user_features.parquet").sort_values("user_idx")
    store.user_feat = uf[["gender_idx","age_idx","occ_idx"]].to_numpy(dtype=np.int64)
    store.genre_mat = np.load(PROC_DIR / "item_genre_features.npy")

    ckpt = torch.load(CKPT_DIR / "best_model.pt", map_location=store.device)
    args = ckpt["args"]
    store.model = TwoTowerModel(
        n_users=ckpt["n_users"], n_items=ckpt["n_items"],
        n_genres=ckpt["n_genres"], n_occs=ckpt["n_occs"],
        hidden_dim=args["hidden_dim"], output_dim=args["output_dim"],
    ).to(store.device)
    store.model.load_state_dict(ckpt["model_state_dict"])
    store.model.eval()

    store.index = faiss.read_index(str(INDEX_DIR / "hnsw.index"))
    print(f"Ready in {(time.time()-t0)*1000:.0f}ms  device={store.device}")


class RecommendRequest(BaseModel):
    user_id: int = Field(..., description="Raw MovieLens user ID (1-6040)")
    top_k:   int = Field(10, ge=1, le=100)

class RecommendResponse(BaseModel):
    user_id: int
    recommendations: list[dict]
    latency_ms: float


@app.post("/recommend", response_model=RecommendResponse)
def recommend(req: RecommendRequest):
    t0 = time.perf_counter()

    if req.user_id not in store.user_map:
        raise HTTPException(404, f"user_id {req.user_id} not found")
    user_idx = store.user_map[req.user_id]

    uf  = store.user_feat[user_idx]
    uid = torch.tensor([user_idx],    dtype=torch.long, device=store.device)
    g   = torch.tensor([int(uf[0])],  dtype=torch.long, device=store.device)
    a   = torch.tensor([int(uf[1])],  dtype=torch.long, device=store.device)
    o   = torch.tensor([int(uf[2])],  dtype=torch.long, device=store.device)

    with torch.no_grad():
        user_vec = store.model.user_tower(uid, g, a, o)
        user_vec_np = user_vec.cpu().numpy().astype(np.float32)

    scores, indices = store.index.search(user_vec_np, req.top_k)

    recommendations = [
        {"movie_id": store.idx_to_movie.get(int(idx), int(idx)),
         "score":    round(float(score), 4)}
        for score, idx in zip(scores[0], indices[0]) if idx >= 0
    ]

    return RecommendResponse(
        user_id=req.user_id,
        recommendations=recommendations,
        latency_ms=round((time.perf_counter() - t0) * 1000, 2),
    )


@app.get("/health")
def health():
    return {"status": "ok", "n_items": store.n_items,
            "device": str(store.device)}


@app.get("/benchmark")
def run_benchmark(n_requests: int = 200):
    import random
    user_ids  = list(store.user_map.keys())
    latencies = []
    for _ in range(n_requests):
        uid = random.choice(user_ids)
        t0  = time.perf_counter()
        recommend(RecommendRequest(user_id=uid, top_k=10))
        latencies.append((time.perf_counter() - t0) * 1000)
    latencies.sort()
    n = len(latencies)
    return {
        "p50_ms":  round(latencies[n//2], 3),
        "p95_ms":  round(latencies[int(n*0.95)], 3),
        "p99_ms":  round(latencies[int(n*0.99)], 3),
        "passed":  latencies[int(n*0.99)] < 30,
        "target":  "<30ms p99",
    }
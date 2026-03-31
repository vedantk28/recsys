"""
scripts/build_index.py
───────────────────────
Builds a FAISS index over item embeddings for sub-10ms ANN retrieval.

FAISS index types we benchmark:
  IndexFlatIP     — exact inner product search (brute force, baseline)
  IndexIVFFlat    — inverted file index (faster, slight recall drop)
  IndexHNSWFlat   — hierarchical navigable small world graph (fastest)

All embeddings are L2-normalised, so inner product == cosine similarity.

Run:  python scripts/build_index.py
"""

import time
import numpy as np
import faiss
from pathlib import Path
import json

EMB_DIR   = Path("embeddings")
INDEX_DIR = Path("indexes"); INDEX_DIR.mkdir(exist_ok=True)
PROC_DIR  = Path("data/processed")

def benchmark(index, query_vecs, k=10, n_runs=200):
    """Measure p50/p99 latency in milliseconds."""
    # Warmup
    for i in range(10):
        index.search(query_vecs[i:i+1], k)
    latencies = []
    for i in range(n_runs):
        q = query_vecs[i % len(query_vecs) : i % len(query_vecs) + 1]
        t0 = time.perf_counter()
        index.search(q, k)
        latencies.append((time.perf_counter() - t0) * 1000)
    latencies.sort()
    return {
        "p50_ms": round(latencies[n_runs//2], 3),
        "p95_ms": round(latencies[int(n_runs*0.95)], 3),
        "p99_ms": round(latencies[int(n_runs*0.99)], 3),
    }

def main():
    item_vecs = np.load(EMB_DIR / "item_embeddings.npy").astype(np.float32)
    user_vecs = np.load(EMB_DIR / "user_embeddings.npy").astype(np.float32)
    n_items, dim = item_vecs.shape
    print(f"Items: {n_items}  Dim: {dim}")

    # Verify unit norm
    norms = np.linalg.norm(item_vecs, axis=1)
    print(f"Embedding norms — mean={norms.mean():.4f}  std={norms.std():.5f}")

    results = {}

    # ── 1. Flat (exact brute-force) ───────────────────────────────
    print("\n[1/3] IndexFlatIP (exact)...")
    flat = faiss.IndexFlatIP(dim)
    flat.add(item_vecs)
    lat = benchmark(flat, user_vecs)
    results["FlatIP"] = lat
    faiss.write_index(flat, str(INDEX_DIR / "flat.index"))
    print(f"  {lat}  ← baseline (exact)")

    # ── 2. IVFFlat (inverted file) ────────────────────────────────
    # nlist = number of Voronoi cells. Rule of thumb: sqrt(n_items).
    # nprobe = cells to search at query time. Higher → more recall, slower.
    print("\n[2/3] IndexIVFFlat (approximate)...")
    nlist  = max(int(np.sqrt(n_items)), 16)
    ivf    = faiss.IndexIVFFlat(faiss.IndexFlatIP(dim), dim,
                                 nlist, faiss.METRIC_INNER_PRODUCT)
    ivf.train(item_vecs)
    ivf.add(item_vecs)
    ivf.nprobe = max(nlist // 8, 1)   # search 12.5% of cells
    lat = benchmark(ivf, user_vecs)
    results["IVFFlat"] = lat
    faiss.write_index(ivf, str(INDEX_DIR / "ivf.index"))
    print(f"  nlist={nlist}  nprobe={ivf.nprobe}")
    print(f"  {lat}")

    # ── 3. HNSW (graph-based, fastest at query time) ──────────────
    # M = edges per node. Higher → better recall, more memory.
    # efSearch = beam width at query time.
    print("\n[3/3] IndexHNSWFlat (graph-based)...")
    hnsw = faiss.IndexHNSWFlat(dim, 32, faiss.METRIC_INNER_PRODUCT)
    hnsw.hnsw.efConstruction = 200   # build time: higher = better graph
    hnsw.hnsw.efSearch        = 64   # query time: higher = better recall
    hnsw.add(item_vecs)
    lat = benchmark(hnsw, user_vecs)
    results["HNSW"] = lat
    faiss.write_index(hnsw, str(INDEX_DIR / "hnsw.index"))
    print(f"  M=32  efSearch=64")
    print(f"  {lat}")

    # ── Summary ───────────────────────────────────────────────────
    print("\n" + "="*55)
    print(f"{'Index':<12} {'p50 ms':>8} {'p95 ms':>8} {'p99 ms':>8}")
    print("="*55)
    for name, lat in results.items():
        target = " ✅ <10ms" if lat["p99_ms"] < 10 else " ❌"
        print(f"{name:<12} {lat['p50_ms']:>8} {lat['p95_ms']:>8} "
              f"{lat['p99_ms']:>8}{target}")
    print("="*55)

    # Save results
    with open(INDEX_DIR / "benchmark.json", "w") as f:
        json.dump(results, f, indent=2)

    print("\n✅  Phase 2 complete.")
    print("    Best index for serving: indexes/hnsw.index")
    print("    Next: python scripts/serve.py  (Phase 4)")

if __name__ == "__main__":
    main()
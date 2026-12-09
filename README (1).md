# Proximo

A vector search engine built from scratch in Python — HNSW approximate nearest-neighbor search, with a hand-written index, a compiled hot path, and a brute-force baseline to verify every result against.

This is a learning project. The goal was never to beat FAISS; it was to understand *how* a vector search engine actually works by building one, and to optimize it honestly — measuring at every step instead of guessing.

## What it does

Given a set of vectors (embeddings), Proximo finds the `k` nearest neighbors to a query vector. It ships with two search implementations:

- **Flat (brute-force):** checks every point. Always exact, slow at scale. Used as the correctness baseline.
- **HNSW:** an approximate index that skips most of the dataset by walking a layered graph. Sub-millisecond queries, ~95%+ recall.

## Quick start

```python
from src.hnsw import HNSW

index = HNSW(M=16, ef_construction=200, ef_search=50)

for vec, label in my_data:
    index.add(vec, label)

results = index.search(query_vector, k=10)   # [(label, distance), ...] closest first
```

## Results

Measured on random vectors, dim=32, k=10, seed=42.

| points | HNSW search | recall@10 | vs brute-force |
|-------:|------------:|----------:|---------------:|
| 1,000  | 0.17 ms/q   | 99.5%     | brute-force wins at this scale |
| 5,000  | 0.30 ms/q   | 97.2%     | roughly even |
| 10,000 | 0.31 ms/q   | 95.0%     | HNSW ~2.2x faster |

Two honest takeaways from the benchmarks:

1. **HNSW is a large-scale tool.** At small datasets, brute-force wins — it's one clean vectorized NumPy call with no graph overhead. HNSW only pulls ahead once "check everything" becomes genuinely expensive. The crossover here is around 10k points.
2. **Recall drops slightly as data grows** (99.5% → 95.0%). That's expected — HNSW is approximate by design, trading a little accuracy for a lot of speed.

## How it's built

- `src/store.py` — vector storage (save/load to disk)
- `src/search.py` — flat brute-force search (the correctness baseline)
- `src/hnsw.py` — the HNSW index: graph construction, layered search, and a Numba-compiled hot loop
- `benchmarks/` — the benchmark + profiling scripts
- `tests/` — correctness checks

The search hot path went through a serious optimization effort — profiling-driven, verified at every stage. **That story is in [OPTIMIZATION.md](OPTIMIZATION.md)** and is honestly the most interesting part of this repo.

## Known limitations / what's next

Being upfront about what this *doesn't* do yet:

- **Build time is the weak point.** Insertion still runs the uncompiled graph-walk, so building 10k points takes ~78s. Search is fully optimized; construction is not. Compiling the build path (over a mutable array-based graph) is the next planned deep-dive.
- **No quantization / compression.** A "rough-then-refine" retrieval layer (compress for a fast shortlist, re-rank precisely) is a planned addition.
- **No metadata filtering** (e.g. "nearest, but only from 2024").
- **In-memory only**, no disk-resident index.

These are deliberate scope choices for a learning project, not oversights — the aim was to build one slice deeply rather than many features shallowly.

## Requirements

```
numpy
numba
```

`pip install -r requirements.txt`

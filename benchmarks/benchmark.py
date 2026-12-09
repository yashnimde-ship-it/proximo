"""Benchmark: HNSW vs. brute-force FlatSearch.

Run this before and after any change to HNSW to see whether it actually
got faster or more accurate. Two numbers matter most:
  - speedup:  how many times faster HNSW answers a query than FlatSearch
  - recall@k: what fraction of FlatSearch's true top-k results HNSW also
              found. FlatSearch checks every point, so it's always
              exactly correct - it's our answer key. HNSW is
              approximate, so recall tells us how close it's getting.
"""

import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from store import VectorStore
from search import FlatSearch
from hnsw import HNSW


def build_dataset(num_points, dim, seed):
    """Generate `num_points` random vectors, each with `dim` numbers."""
    rng = np.random.default_rng(seed)
    return rng.random((num_points, dim))


def run_one_size(num_points, dim, k, num_queries, seed):
    """Build both indexes for one dataset size and benchmark them against each other."""
    vectors = build_dataset(num_points, dim, seed)
    # A different seed for queries so they aren't identical to stored points.
    queries = np.random.default_rng(seed + 1).random((num_queries, dim))

    # --- Build both indexes on the same data ---
    flat_store = VectorStore()
    for i, vector in enumerate(vectors):
        flat_store.add(vector, f"point-{i}")
    flat_search = FlatSearch(flat_store)

    hnsw = HNSW()
    build_start = time.perf_counter()
    for i, vector in enumerate(vectors):
        hnsw.add(vector, f"point-{i}")
    build_time = time.perf_counter() - build_start

    # --- Run every query through both, timing each one separately ---
    flat_time = 0.0
    hnsw_time = 0.0
    total_overlap = 0

    for query in queries:
        start = time.perf_counter()
        flat_results = flat_search.search(query, k)
        flat_time += time.perf_counter() - start

        start = time.perf_counter()
        hnsw_results = hnsw.search(query, k)
        hnsw_time += time.perf_counter() - start

        # recall@k for this query: how many of FlatSearch's true top-k
        # labels did HNSW also return (regardless of order)?
        flat_labels = {label for label, _ in flat_results}
        hnsw_labels = {label for label, _ in hnsw_results}
        total_overlap += len(flat_labels & hnsw_labels)

    recall_at_k = total_overlap / (num_queries * k)
    speedup = flat_time / hnsw_time if hnsw_time > 0 else float("inf")

    return {
        "num_points": num_points,
        "build_time": build_time,
        "flat_time": flat_time,
        "hnsw_time": hnsw_time,
        "speedup": speedup,
        "recall_at_k": recall_at_k,
    }


def print_results_table(results):
    """Print one row per dataset size in a clean, aligned table."""
    header = (
        f"{'points':>8} | {'build(s)':>9} | {'flat(s)':>9} | "
        f"{'hnsw(s)':>9} | {'speedup':>8} | {'recall@k':>9}"
    )
    print(header)
    print("-" * len(header))
    for r in results:
        print(
            f"{r['num_points']:>8} | "
            f"{r['build_time']:>9.3f} | "
            f"{r['flat_time']:>9.3f} | "
            f"{r['hnsw_time']:>9.3f} | "
            f"{r['speedup']:>7.1f}x | "
            f"{r['recall_at_k']:>9.1%}"
        )


def main():
    parser = argparse.ArgumentParser(
        description="Benchmark HNSW against brute-force FlatSearch."
    )
    parser.add_argument(
        "--sizes", type=int, nargs="+", default=[1000, 5000, 10000],
        help="Dataset sizes to benchmark, one row per size (default: 1000 5000 10000).",
    )
    parser.add_argument("--dim", type=int, default=32, help="Dimensions per vector.")
    parser.add_argument("--k", type=int, default=10, help="Number of nearest neighbors to retrieve.")
    parser.add_argument(
        "--num-queries", type=int, default=100,
        help="Number of random queries to run per dataset size.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed, for reproducible runs.")
    args = parser.parse_args()

    print(f"dim={args.dim}, k={args.k}, queries={args.num_queries}, seed={args.seed}\n")

    results = [
        run_one_size(size, args.dim, args.k, args.num_queries, args.seed)
        for size in args.sizes
    ]
    print_results_table(results)


if __name__ == "__main__":
    main()

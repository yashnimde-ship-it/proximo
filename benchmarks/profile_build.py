"""Profile the HNSW build loop with cProfile.

cProfile records exactly which functions the time during add() actually
goes to - call counts, time spent in each function itself, and time
spent in each function plus everything it calls. That lets us optimize
the real bottleneck instead of guessing based on a hunch.
"""

import argparse
import os
import pstats
import sys
from cProfile import Profile

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from hnsw import HNSW


def build_dataset(num_points, dim, seed):
    """Generate `num_points` random vectors, each with `dim` numbers."""
    rng = np.random.default_rng(seed)
    return rng.random((num_points, dim))


def main():
    parser = argparse.ArgumentParser(description="Profile the HNSW build loop.")
    parser.add_argument("--num-points", type=int, default=3000, help="Number of points to insert.")
    parser.add_argument("--dim", type=int, default=32, help="Dimensions per vector.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed, for reproducible runs.")
    args = parser.parse_args()

    vectors = build_dataset(args.num_points, args.dim, args.seed)
    hnsw = HNSW()

    # Only the build loop itself is profiled - dataset generation and
    # setup happen outside so they don't pollute the numbers.
    profiler = Profile()
    profiler.enable()
    for i, vector in enumerate(vectors):
        hnsw.add(vector, f"point-{i}")
    profiler.disable()

    print(
        f"Profiled building an HNSW index of {args.num_points} points "
        f"(dim={args.dim}, seed={args.seed})\n"
    )

    stats = pstats.Stats(profiler).sort_stats("cumulative")
    stats.print_stats(15)


if __name__ == "__main__":
    main()

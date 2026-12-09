"""Brute-force ("flat") search over a VectorStore.

This checks every single point to find the nearest ones. It's the
simple, obviously-correct version — the "answer key" we can later use
to check a faster search method against.
"""

import numpy as np


class FlatSearch:
    """Finds the nearest vectors to a query by checking every point."""

    def __init__(self, store):
        # Keep a reference to the VectorStore we'll be searching over.
        self._store = store

    def search(self, query_vector, k):
        """Return the k nearest (label, distance) pairs to query_vector, closest first."""
        query_vector = np.asarray(query_vector, dtype=np.float64)
        vectors = self._store._vectors

        # Euclidean distance from the query to every stored vector at once.
        # (vectors - query_vector) subtracts the query from every row.
        # Squaring, summing across each row (axis=1), then square-rooting
        # gives the straight-line distance for every point in one shot —
        # no Python for-loop needed.
        distances = np.sqrt(np.sum((vectors - query_vector) ** 2, axis=1))

        # argsort gives the indices that would sort distances smallest-first;
        # we only need the first k of them.
        nearest_indices = np.argsort(distances)[:k]

        return [
            (self._store._labels[i], distances[i])
            for i in nearest_indices
        ]

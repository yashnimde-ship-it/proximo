"""A simple in-memory store for vectors and their labels.

This is the foundation of a vector search engine. It just holds the
data for now — no searching yet, that comes later.
"""

import numpy as np


class VectorStore:
    """Holds a collection of vectors, each paired with a label."""

    def __init__(self):
        # We keep vectors as a 2D NumPy array of shape (num_vectors, dimension).
        # It starts as None because we don't know the vector dimension yet —
        # we'll figure that out from the very first vector that gets added.
        self._vectors = None
        # Labels are just stored in a plain Python list, in the same order
        # as the rows of self._vectors, so labels[i] describes vectors[i].
        self._labels = []

    def add(self, vector, label):
        """Add one vector and its label to the store."""
        # Make sure the incoming vector is a NumPy array of floats,
        # even if the caller passed in a plain Python list.
        vector = np.asarray(vector, dtype=np.float64)

        if self._vectors is None:
            # First vector added: create the array with one row.
            self._vectors = vector.reshape(1, -1)
        else:
            # Stack the new vector on as another row of the array.
            self._vectors = np.vstack([self._vectors, vector])

        self._labels.append(label)

    def get(self, index):
        """Return the (vector, label) pair stored at the given position."""
        if self._vectors is None:
            raise IndexError("VectorStore is empty")
        return self._vectors[index], self._labels[index]

    def size(self):
        """Return how many vectors are currently stored."""
        return len(self._labels)

    def save(self, filepath):
        """Save all vectors and labels to a file so they can be loaded later."""
        # np.savez writes multiple arrays into one .npz file.
        # We convert labels to a NumPy array of objects so any label type
        # (strings, numbers, etc.) can be saved alongside the vectors.
        np.savez(
            filepath,
            vectors=self._vectors,
            labels=np.array(self._labels, dtype=object),
        )

    def load(self, filepath):
        """Load vectors and labels from a file previously created with save()."""
        # allow_pickle=True is needed because labels were saved as an
        # object array (they could be strings, ints, etc.).
        data = np.load(filepath, allow_pickle=True)
        self._vectors = data["vectors"]
        self._labels = list(data["labels"])

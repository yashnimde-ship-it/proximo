"""Quick manual check that FlatSearch finds the right nearest neighbors."""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from store import VectorStore
from search import FlatSearch

store = VectorStore()
store.add([1.0, 2.0, 3.0], "near")
store.add([1.5, 2.5, 3.5], "close")
store.add([50.0, 50.0, 50.0], "far")
store.add([1.2, 2.1, 3.1], "closest")

search = FlatSearch(store)
results = search.search([1.0, 2.0, 3.0], k=3)

print("Nearest 3 to [1.0, 2.0, 3.0]:")
for label, distance in results:
    print(f"  {label}: distance={distance:.4f}")

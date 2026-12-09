"""Quick manual check that VectorStore works end-to-end."""

import os
import sys

# Let this script find src/store.py regardless of where it's run from.
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from store import VectorStore

# 1. Create a VectorStore
store = VectorStore()

# 2. Add 3 simple vectors with text labels
store.add([1.0, 2.0, 3.0], "first")
store.add([4.0, 5.0, 6.0], "second")
store.add([7.0, 8.0, 9.0], "third")

# 3. Print the size (should be 3)
print("Size after adding 3 vectors:", store.size())

# 4. Get and print the point at position 1 with its label
vector, label = store.get(1)
print("Point at position 1:", vector, "label:", label)

# 5. Save, load into a fresh store, and confirm the size survived
save_path = os.path.join(os.path.dirname(__file__), "..", "data", "test.npz")
store.save(save_path)

fresh_store = VectorStore()
fresh_store.load(save_path)
print("Size after save/load:", fresh_store.size())

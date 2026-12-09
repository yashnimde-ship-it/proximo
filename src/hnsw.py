"""HNSW (Hierarchical Navigable Small World) approximate nearest-neighbor search.

The big idea: instead of checking every point (like FlatSearch does),
build a graph where each point is connected to a handful of its
neighbors. To search, you start at one "entry point" and repeatedly
hop to whichever neighbor is closest to your query - a "greedy walk" -
until you can't get any closer. That gets you *near* the answer fast.

The "hierarchical" part stacks several of these graphs on top of each
other, like floors of a building:
  - Layer 0 (the ground floor) has every single point in it.
  - Higher layers have fewer and fewer points, chosen at random.
Searching starts on the top (sparsest) layer, which lets you cross big
distances in just a few hops, then works its way down to layer 0 for
fine-grained accuracy. This is what makes it much faster than
brute-force while still finding (approximately) the right answer.

Performance notes (same algorithm and results as the first version,
just done with less wasted work):
  - Batched distances: whenever we need the distance from a query to a
    *group* of points (a node's neighbors, say), we hand the whole
    group to NumPy in one call instead of looping and calling NumPy
    once per point. One call over 20 points is much faster than 20
    calls over 1 point each, because each individual NumPy call has
    its own fixed overhead.
  - Squared distances: comparing "is A closer than B?" gives the same
    answer whether you compare true distances or *squared* distances,
    since squaring (and its opposite, square-rooting) never changes
    which of two non-negative numbers is bigger. So internally, while
    walking the graph and picking neighbors, we skip the square root
    and compare squared distances instead - same ordering, less math.
    We only take the square root at the very end, when handing back
    real distances to whoever called search().
  - Pre-allocated storage: rather than rebuilding the entire vectors
    array every time a point is added (like a naive vstack-per-add
    would), we keep a big NumPy array with spare rows in it, and only
    allocate a new (bigger) one on the rare occasions we run out of
    room - doubling the capacity each time so that happens less and
    less often as the store grows.
  - Numba-compiled distance core: profiling showed the distance
    computation gets called hundreds of thousands of times per build,
    each time on a small batch (a node's ~16-32 neighbors). At that
    call volume, even a single fast vectorized NumPy call still costs
    something just to *be called* - Python has to interpret the call,
    and NumPy has to check types/shapes and dispatch, every single
    time. _squared_distances below is compiled ahead-of-time into
    actual machine code by Numba's @njit, so its inner loop runs
    without the Python interpreter (or NumPy's call-dispatch overhead)
    involved at all - only the math itself is left.

Public API: add(), search(), and size() are what callers should use.
search() is the Numba-compiled path - the fastest and most-tested of
several search implementations written along the way. The others
(_search_dict, _search_csr, _search_csr_arrays) are kept as internal,
underscore-prefixed methods purely as a record of that optimization
journey (see OPTIMIZATION.md) - correct, but not meant for normal use.
"""

import heapq
import math
import random

import numpy as np
from numba import njit


@njit(cache=True)
def _squared_distances_gather(vectors, indices, query):
    """Row-wise squared Euclidean distance for a *subset* of rows,
    picked out by index inside the compiled loop itself.

    This is a plain module-level function (not a method) because Numba
    compiles it once, ahead of time, into a standalone machine-code
    routine - it isn't a Python method call at all once compiled, just
    a jump straight into compiled code. `cache=True` saves that
    compiled version to disk so only the very first call in a process
    pays the compilation cost; every later call (even in a future run)
    reuses it.

    The previous version of this function took an already-gathered
    array of just the wanted rows, which meant Python had to build that
    small temporary array (via fancy indexing) before every single
    call - and profiling showed that gather step was itself costing
    more than the compiled math. Here we instead hand the *entire*
    stored vectors array in once and let the compiled loop read
    `vectors[idx, j]` directly for whichever rows `indices` names -
    no temporary array is ever allocated in Python for this call.

    vectors: full 2D float64 array of ALL stored vectors (n_points x dim)
    indices: 1D int64 array of which rows of `vectors` to measure
    query: 1D float64 array (dim,)
    returns: 1D float64 array of squared distances, one per entry of indices
    """
    n = indices.shape[0]
    out = np.empty(n, dtype=np.float64)
    for i in range(n):
        idx = indices[i]
        s = 0.0
        for j in range(vectors.shape[1]):
            d = vectors[idx, j] - query[j]
            s += d * d
        out[i] = s
    return out


# ----------------------------------------------------------------------
# Array-based binary heaps, for the "array" search path (stage 2)
# ----------------------------------------------------------------------
#
# Python's heapq works on a list of (distance, index) tuples, which is
# simple and correct but isn't something Numba can compile - Numba needs
# flat, fixed-type NumPy arrays, not Python lists of tuples. These four
# functions do the exact same job as heapq.heappush/heappop, but on a
# pair of parallel NumPy arrays (one for distances, one for point
# indices) plus a plain integer `size` tracking how much of those arrays
# is currently "live" heap content. They only ever touch flat arrays and
# integers/floats - no Python lists, tuples, or objects - so as of stage
# 3 they're compiled with @njit too: exactly the same logic as when they
# were plain Python in stage 2, just now able to be called both from
# ordinary Python code (_search_csr_arrays) and from other @njit-compiled
# functions (search's layer-0 search, below).
#
# Both a min-heap (smallest distance at the root) and a max-heap
# (largest distance at the root) are needed: the "candidates" frontier
# wants to expand the *closest* unexplored node next (min-heap), while
# the "found" results list wants to instantly know its *worst* (largest
# distance) member so it can be evicted once a closer point turns up
# (max-heap).

@njit(cache=True)
def _min_heap_push(dists, idxs, size, dist, idx):
    """Push (dist, idx) into the first `size` slots of dists/idxs,
    treated as a binary min-heap, and sift it up into place. Returns the
    new size."""
    dists[size] = dist
    idxs[size] = idx
    i = size
    while i > 0:
        parent = (i - 1) // 2
        if dists[parent] <= dists[i]:
            break
        dists[parent], dists[i] = dists[i], dists[parent]
        idxs[parent], idxs[i] = idxs[i], idxs[parent]
        i = parent
    return size + 1


@njit(cache=True)
def _min_heap_pop(dists, idxs, size):
    """Remove and return the smallest (dist, idx) from a size-`size`
    binary min-heap in dists/idxs, sifting the last element down into
    place. Returns (dist, idx, new_size)."""
    top_dist = dists[0]
    top_idx = idxs[0]
    size -= 1
    dists[0] = dists[size]
    idxs[0] = idxs[size]
    i = 0
    while True:
        left = 2 * i + 1
        right = 2 * i + 2
        smallest = i
        if left < size and dists[left] < dists[smallest]:
            smallest = left
        if right < size and dists[right] < dists[smallest]:
            smallest = right
        if smallest == i:
            break
        dists[i], dists[smallest] = dists[smallest], dists[i]
        idxs[i], idxs[smallest] = idxs[smallest], idxs[i]
        i = smallest
    return top_dist, top_idx, size


@njit(cache=True)
def _max_heap_push(dists, idxs, size, dist, idx):
    """Same as _min_heap_push, but keeps the *largest* distance at the
    root instead of the smallest. Returns the new size."""
    dists[size] = dist
    idxs[size] = idx
    i = size
    while i > 0:
        parent = (i - 1) // 2
        if dists[parent] >= dists[i]:
            break
        dists[parent], dists[i] = dists[i], dists[parent]
        idxs[parent], idxs[i] = idxs[i], idxs[parent]
        i = parent
    return size + 1


@njit(cache=True)
def _max_heap_pop(dists, idxs, size):
    """Same as _min_heap_pop, but for a max-heap (root is the largest
    distance). Returns (dist, idx, new_size)."""
    top_dist = dists[0]
    top_idx = idxs[0]
    size -= 1
    dists[0] = dists[size]
    idxs[0] = idxs[size]
    i = 0
    while True:
        left = 2 * i + 1
        right = 2 * i + 2
        largest = i
        if left < size and dists[left] > dists[largest]:
            largest = left
        if right < size and dists[right] > dists[largest]:
            largest = right
        if largest == i:
            break
        dists[i], dists[largest] = dists[largest], dists[i]
        idxs[i], idxs[largest] = idxs[largest], idxs[i]
        i = largest
    return top_dist, top_idx, size


@njit(cache=True)
def _squared_distance_single(vectors, index, query):
    """Squared Euclidean distance from one stored point to the query -
    the single-point equivalent of _squared_distances_gather, used below
    to score the entry point before the batched neighbor scoring starts.
    """
    s = 0.0
    for j in range(vectors.shape[1]):
        d = vectors[index, j] - query[j]
        s += d * d
    return s


@njit(cache=True)
def _search_layer0_njit(vectors, offsets, neighbors, query, entry_point, ef, k, num_points):
    """The layer-0 ef-bounded frontier search (stage 2's
    _search_layer_csr_arrays), compiled to machine code.

    This is a plain module-level function, not a method - it takes no
    `self`. Numba's @njit can only compile plain functions built out of
    flat arrays, scalars, and loops; it cannot compile a Python method
    (which implicitly carries `self`, an ordinary Python object), a
    dict-based graph, or Python containers like sets/lists/heapq. So
    everything this function needs - the vectors, the layer-0 graph as
    CSR arrays, the query, and a handful of plain int scalars - is
    passed in directly as arguments instead of being read off `self`.
    The visited array and both array-heaps are allocated right here,
    inside the compiled function, with explicit dtypes (np.bool_ for
    visited, np.int64 for indices, np.float64 for distances) so Numba
    knows exactly what machine types it's working with.

    vectors: full 2D float64 array of ALL stored points (n_points x dim)
    offsets, neighbors: the CSR arrays for layer 0 (see _freeze())
    query: 1D float64 array (dim,)
    entry_point: index to start the search from (already found by the
        plain-Python greedy walk through the upper layers)
    ef: how many candidates to keep in the "found" frontier
    k: how many nearest results to return
    num_points: total stored points, used to size the visited array
    returns: (indices, squared_distances) arrays, length min(k, however
        many results were found), sorted closest first
    """
    visited = np.zeros(num_points, dtype=np.bool_)
    visited[entry_point] = True

    entry_dist = _squared_distance_single(vectors, entry_point, query)

    # candidates: min-heap of nodes still worth exploring. A node is
    # only ever pushed once (visited prevents duplicates), so
    # num_points slots is always enough room, however far the search
    # ends up spreading.
    cand_dists = np.empty(num_points, dtype=np.float64)
    cand_idxs = np.empty(num_points, dtype=np.int64)
    cand_size = 0
    cand_size = _min_heap_push(cand_dists, cand_idxs, cand_size, entry_dist, entry_point)

    # found: max-heap of the ef best results seen so far - never allowed
    # to grow past ef, so ef + 1 slots is always enough room.
    found_dists = np.empty(ef + 1, dtype=np.float64)
    found_idxs = np.empty(ef + 1, dtype=np.int64)
    found_size = 0
    found_size = _max_heap_push(found_dists, found_idxs, found_size, entry_dist, entry_point)
    if found_size > ef:
        _, _, found_size = _max_heap_pop(found_dists, found_idxs, found_size)

    while cand_size > 0:
        current_dist, current, cand_size = _min_heap_pop(cand_dists, cand_idxs, cand_size)
        worst_found_dist = found_dists[0] if found_size > 0 else np.inf
        if current_dist > worst_found_dist and found_size >= ef:
            # Nothing left to explore could possibly beat our worst kept
            # result, and we already have enough of them - stop.
            break

        start = offsets[current]
        end = offsets[current + 1]

        # Gather this node's not-yet-visited neighbors into a small
        # scratch array (bounded by its own neighbor count) before
        # batch-scoring them - same shape as the stage-2 list
        # comprehension, just built out of a preallocated array instead.
        local_idxs = np.empty(end - start, dtype=np.int64)
        local_count = 0
        for p in range(start, end):
            n = neighbors[p]
            if not visited[n]:
                visited[n] = True
                local_idxs[local_count] = n
                local_count += 1

        if local_count == 0:
            continue

        local_dists = _squared_distances_gather(vectors, local_idxs[:local_count], query)

        for i in range(local_count):
            d = local_dists[i]
            neighbor = local_idxs[i]
            worst_found_dist = found_dists[0] if found_size > 0 else np.inf
            if found_size < ef or d < worst_found_dist:
                cand_size = _min_heap_push(cand_dists, cand_idxs, cand_size, d, neighbor)
                found_size = _max_heap_push(found_dists, found_idxs, found_size, d, neighbor)
                if found_size > ef:
                    _, _, found_size = _max_heap_pop(found_dists, found_idxs, found_size)

    order = np.argsort(found_dists[:found_size])
    result_count = k if k < found_size else found_size
    result_idxs = np.empty(result_count, dtype=np.int64)
    result_dists = np.empty(result_count, dtype=np.float64)
    for i in range(result_count):
        result_idxs[i] = found_idxs[order[i]]
        result_dists[i] = found_dists[order[i]]
    return result_idxs, result_dists


class HNSW:
    """Approximate nearest-neighbor index using the HNSW algorithm."""

    def __init__(self, M=16, ef_construction=200, ef_search=50):
        # M = how many neighbors each point keeps on layers above the
        # ground floor. Layer 0 gets to keep more (2*M) because it has to
        # do the heavy lifting of the final, precise search.
        self.M = M
        self.M0 = 2 * M
        # ef_construction = how wide a net we cast while *building* the
        # graph, to find good neighbors for a new point.
        self.ef_construction = ef_construction
        # ef_search = how wide a net we cast while *querying*, on the
        # bottom layer. Bigger = more accurate but slower.
        self.ef_search = ef_search

        # Controls how quickly the number of points per layer shrinks as
        # you go up. This is the standard constant from the HNSW paper.
        self._level_mult = 1.0 / math.log(M)

        # Vectors live in a pre-allocated NumPy array: self._vectors has
        # room for self._capacity rows, but only the first self._count of
        # them are actually filled in and valid. Adding a point is
        # normally just "write into the next free row" - no rebuilding.
        # We only find out the dimensionality (and allocate the array)
        # once the first point arrives.
        self._vectors = None
        self._capacity = 0
        self._count = 0
        self._labels = []

        # One graph per layer. self._layer_graphs[layer] is a dict:
        #   {point_index: [neighbor_index, neighbor_index, ...]}
        # A point only appears in the graphs for layer 0 up to its own
        # top layer - it doesn't exist any higher than that.
        self._layer_graphs = []

        # The entry point is where every search and every insertion
        # starts from. It's always the point that currently has the
        # highest layer of any point in the index.
        self._entry_point = None
        self._top_level = -1

        # A flat (CSR) copy of the graph, built lazily by _freeze() the
        # first time search() (or one of the internal _search_csr* paths)
        # is called. None until then. This is a read-only snapshot for
        # searching - it does NOT get updated by add(), so if more points
        # are inserted after freezing, call _freeze() again before
        # trusting search() results.
        self._csr_layers = None

    def size(self):
        """Return how many points are currently stored."""
        return self._count

    def _ensure_capacity(self, vector):
        """Make sure self._vectors has room for one more row.

        The first call allocates an initial block of rows sized off this
        vector's dimensionality. After that, whenever the array fills up
        we double its capacity and copy the existing rows into the new,
        bigger array. Doubling means reallocations get rarer and rarer as
        the store grows, so the *average* cost of adding a point stays
        low, unlike rebuilding the whole array on every single add.
        """
        if self._vectors is None:
            initial_capacity = 64
            self._vectors = np.empty((initial_capacity, vector.shape[0]), dtype=np.float64)
            self._capacity = initial_capacity
        elif self._count == self._capacity:
            new_capacity = self._capacity * 2
            new_vectors = np.empty((new_capacity, self._vectors.shape[1]), dtype=np.float64)
            new_vectors[: self._count] = self._vectors[: self._count]
            self._vectors = new_vectors
            self._capacity = new_capacity

    def _squared_distance(self, index, query_vector):
        """Squared Euclidean distance from one stored point to the query.

        Skips the square root - see the module docstring's "squared
        distances" note for why that's safe when we only need to compare.
        """
        diff = self._vectors[index] - query_vector
        return float(np.dot(diff, diff))

    def _distances_to(self, indices, query_vector):
        """Squared Euclidean distance from the query to a whole batch of
        stored points, letting the Numba-compiled _squared_distances_gather
        function above pick out the wanted rows itself.

        Profiling showed this gets called hundreds of thousands of times
        during a build, each time on a small batch of neighbors (a
        node's ~16-32 connections). Once the distance math itself was
        compiled, the next-biggest cost turned out to be the Python-side
        `self._vectors[indices]` fancy-indexing we used to do here - that
        allocates a brand-new small array on *every single call*, purely
        so the compiled function would have something contiguous to read.
        Now we skip that: we hand the compiled function the full
        `self._vectors` array (already one contiguous float64 block, see
        _ensure_capacity) plus the list of row numbers we want, and it
        reads straight from the right rows inside the compiled loop - no
        gather step, no temporary array, on the Python side at all.
        """
        index_array = np.asarray(indices, dtype=np.int64)
        query = np.ascontiguousarray(query_vector, dtype=np.float64)
        return _squared_distances_gather(self._vectors, index_array, query)

    def _random_level(self):
        """Randomly pick how high a new point's tower of layers goes.

        This uses an exponentially-decaying distribution: level 0 is by
        far the most likely outcome, level 1 much less likely, level 2
        rarer still, and so on. That's what keeps the top layers sparse.
        """
        r = max(random.random(), 1e-12)  # guard against log(0)
        return int(-math.log(r) * self._level_mult)

    # ------------------------------------------------------------------
    # Building the graph
    # ------------------------------------------------------------------

    def add(self, vector, label):
        """Insert a new point into the graph."""
        vector = np.asarray(vector, dtype=np.float64)
        self._ensure_capacity(vector)
        new_index = self._count
        self._vectors[new_index] = vector
        self._count += 1
        self._labels.append(label)

        level = self._random_level()
        while len(self._layer_graphs) <= level:
            self._layer_graphs.append({})

        # The very first point in the index has nothing to connect to -
        # it just becomes the entry point.
        if self._entry_point is None:
            for layer in range(level + 1):
                self._layer_graphs[layer][new_index] = []
            self._entry_point = new_index
            self._top_level = level
            return

        entry = self._entry_point

        # Step 1: above both the new point's level and any layer we're
        # about to make real connections on, we don't need a wide search -
        # just a single greedy walk (always step to the closest neighbor)
        # to slide our entry point over near the new vector before we
        # start doing real work lower down.
        for layer in range(self._top_level, level, -1):
            entry = self._greedy_walk(vector, entry, layer)

        # Step 2: if the new point's level is higher than anything the
        # index has seen before, it starts out alone up there - later
        # points will connect to it as they're inserted.
        for layer in range(self._top_level + 1, level + 1):
            self._layer_graphs[layer][new_index] = []

        # Step 3: from min(level, top_level) down to layer 0, actually
        # find nearby points and wire the new point into the graph as
        # everyone's neighbor.
        entry_points = [entry]
        for layer in range(min(level, self._top_level), -1, -1):
            found = self._search_layer(vector, entry_points, self.ef_construction, layer)
            max_neighbors = self.M0 if layer == 0 else self.M
            neighbors = [idx for _, idx in found[:max_neighbors]]
            self._connect(new_index, neighbors, layer, max_neighbors)
            # Next layer down starts its search from what we just found.
            entry_points = [idx for _, idx in found]

        # If this point climbed higher than the current entry point, it
        # takes over as the new entry point for future searches/inserts.
        if level > self._top_level:
            self._entry_point = new_index
            self._top_level = level

    def _connect(self, point_index, neighbors, layer, max_neighbors):
        """Wire point_index to each of `neighbors` on `layer`, both ways.

        Connections in HNSW are meant to be symmetric: if A lists B as a
        neighbor, B should list A too. Adding a new edge can push an
        existing point over its neighbor limit, so we trim it back down
        to its closest `max_neighbors` neighbors afterward (scored with
        one batched distance call rather than one-by-one).
        """
        graph = self._layer_graphs[layer]
        graph[point_index] = list(neighbors)

        for neighbor in neighbors:
            graph.setdefault(neighbor, [])
            if point_index not in graph[neighbor]:
                graph[neighbor].append(point_index)

            if len(graph[neighbor]) > max_neighbors:
                candidates = graph[neighbor]
                sq_dists = self._distances_to(candidates, self._vectors[neighbor])
                closest_order = np.argsort(sq_dists)[:max_neighbors]
                graph[neighbor] = [candidates[i] for i in closest_order]

    def _greedy_walk(self, query_vector, start, layer):
        """Greedy walk: keep stepping to whichever neighbor is closest to
        the query, and stop as soon as no neighbor beats where you are.

        This is the core movement of HNSW - cheap, and on the sparse top
        layers it can cross large distances in just a few hops. All of a
        node's neighbors are scored against the query in one batched
        NumPy call, then we just look for the smallest result.
        """
        current = start
        current_dist = self._squared_distance(current, query_vector)
        while True:
            neighbors = self._layer_graphs[layer].get(current, [])
            if not neighbors:
                return current

            neighbor_dists = self._distances_to(neighbors, query_vector)
            best = int(np.argmin(neighbor_dists))
            best_dist = neighbor_dists[best]

            if best_dist < current_dist:
                current = neighbors[best]
                current_dist = best_dist
            else:
                # None of our neighbors are any closer - we've reached a
                # local optimum on this layer, so stop here.
                return current

    def _search_layer(self, query_vector, entry_points, ef, layer):
        """Explore `layer` starting from entry_points, keeping track of
        the `ef` closest points found so far (by squared distance -
        same ordering as true distance, less work to compute). Unlike a
        plain greedy walk, this backtracks through a whole frontier of
        candidates instead of following a single path, so it's less
        likely to miss a nearby point. Returns a list of
        (squared_distance, index), closest first.

        This is used both while building the graph (to pick neighbors for
        a new point) and while answering real queries on layer 0.
        """
        visited = set(entry_points)
        initial_dists = self._distances_to(entry_points, query_vector)
        candidates = list(zip(initial_dists.tolist(), entry_points))
        heapq.heapify(candidates)  # min-heap: closest candidate first
        found = [(-d, p) for d, p in candidates]
        heapq.heapify(found)  # max-heap (negated): worst kept result first

        while candidates:
            current_dist, current = heapq.heappop(candidates)
            worst_found_dist = -found[0][0]
            if current_dist > worst_found_dist and len(found) >= ef:
                # Nothing left to explore could possibly beat our worst
                # kept result, and we already have enough of them - stop.
                break

            # Gather this node's not-yet-visited neighbors and score all
            # of them against the query in one batched NumPy call, rather
            # than computing each neighbor's distance in its own call.
            neighbors = [n for n in self._layer_graphs[layer].get(current, []) if n not in visited]
            if not neighbors:
                continue
            visited.update(neighbors)
            neighbor_dists = self._distances_to(neighbors, query_vector)

            for d, neighbor in zip(neighbor_dists.tolist(), neighbors):
                worst_found_dist = -found[0][0]
                if len(found) < ef or d < worst_found_dist:
                    heapq.heappush(candidates, (d, neighbor))
                    heapq.heappush(found, (-d, neighbor))
                    if len(found) > ef:
                        heapq.heappop(found)  # drop the current worst

        return sorted(((-d, p) for d, p in found), key=lambda pair: pair[0])

    # ------------------------------------------------------------------
    # Searching the graph (dict-based - kept for reference only)
    # ------------------------------------------------------------------

    def _search_dict(self, query_vector, k):
        """The original dict-based search. Kept for reference as the
        starting point of the optimization journey documented in
        OPTIMIZATION.md (see also _search_csr and _search_csr_arrays) -
        not the public API. Use search() instead, which is the
        Numba-compiled path and the fastest, most-tested of the four.

        Return the k nearest (label, distance) pairs to query_vector, closest first.
        """
        if self._entry_point is None:
            return []
        query_vector = np.asarray(query_vector, dtype=np.float64)

        # Start at the entry point on the top layer and greedily walk
        # toward the query, one layer at a time, all the way down to
        # (but not including) layer 0.
        entry = self._entry_point
        for layer in range(self._top_level, 0, -1):
            entry = self._greedy_walk(query_vector, entry, layer)

        # On layer 0, switch from a single greedy path to a wider search
        # (ef_search candidates) so we don't miss neighbors the greedy
        # walk happened to step past.
        ef = max(self.ef_search, k)
        found = self._search_layer(query_vector, [entry], ef, 0)

        # found holds *squared* distances (that's all we needed to rank
        # them). Only now, for the results we actually hand back, do we
        # pay for the square root to get true Euclidean distances.
        best = found[:k]
        return [(self._labels[idx], math.sqrt(sq_dist)) for sq_dist, idx in best]

    # ------------------------------------------------------------------
    # CSR (flat-array) graph representation, for searching only
    # ------------------------------------------------------------------
    #
    # Everything above stores the graph as Python dicts of Python lists -
    # great for building (easy to grow one node's neighbor list at a
    # time), but each lookup pays Python's dict-hashing and list-object
    # overhead. A CSR ("compressed sparse row") layout instead packs
    # *every* node's neighbors into one single flat NumPy array back to
    # back, plus a small array of "where does each node's slice start"
    # offsets. That's the standard trick for representing a graph (or
    # any list-of-lists with wildly different lengths) as flat arrays
    # instead of nested Python objects. This stage only adds the CSR
    # arrays and a matching _search_csr() that reads from them - it's a
    # correctness-first stepping stone, not optimized for speed yet.

    def _freeze(self):
        """Convert self._layer_graphs (dicts of lists) into a flat CSR
        representation stored in self._csr_layers, for fast read-only
        searching.

        For each layer we build two arrays:
          - neighbors: every node's neighbor indices, concatenated back
            to back, in node-index order (node 0's neighbors first, then
            node 1's, and so on).
          - offsets: length (num_points + 1). Node i's neighbors are the
            slice neighbors[offsets[i]:offsets[i+1]]. A node with no
            neighbors on this layer (including one that doesn't exist on
            this layer at all) simply gets an empty slice, i.e.
            offsets[i] == offsets[i+1].
        """
        self._csr_layers = []
        num_points = self._count

        for layer in range(len(self._layer_graphs)):
            graph = self._layer_graphs[layer]

            # First pass: look up each node's neighbor list once, and use
            # its length to work out where that node's slice will start
            # and end in the flat array we're about to build.
            neighbor_lists = [graph.get(node, []) for node in range(num_points)]
            offsets = np.zeros(num_points + 1, dtype=np.int64)
            for node in range(num_points):
                offsets[node + 1] = offsets[node] + len(neighbor_lists[node])

            # Second pass: write every node's neighbors into its slice of
            # one flat array.
            neighbors = np.empty(int(offsets[-1]), dtype=np.int64)
            for node in range(num_points):
                start, end = offsets[node], offsets[node + 1]
                neighbors[start:end] = neighbor_lists[node]

            self._csr_layers.append((offsets, neighbors))

    def _csr_neighbors(self, layer, node):
        """Return `node`'s neighbors on `layer` as a NumPy array, read
        directly out of the flat CSR arrays via offsets[node]:offsets[node+1].
        """
        offsets, neighbors = self._csr_layers[layer]
        return neighbors[offsets[node]:offsets[node + 1]]

    def _greedy_walk_csr(self, query_vector, start, layer):
        """Same greedy walk as _greedy_walk, but reading neighbors from
        the CSR arrays via _csr_neighbors instead of the dict-based
        self._layer_graphs. See _greedy_walk for the full explanation.
        """
        current = start
        current_dist = self._squared_distance(current, query_vector)
        while True:
            neighbors = self._csr_neighbors(layer, current)
            if len(neighbors) == 0:
                return current

            neighbor_dists = self._distances_to(neighbors, query_vector)
            best = int(np.argmin(neighbor_dists))
            best_dist = neighbor_dists[best]

            if best_dist < current_dist:
                current = int(neighbors[best])
                current_dist = best_dist
            else:
                # None of our neighbors are any closer - we've reached a
                # local optimum on this layer, so stop here.
                return current

    def _search_layer_csr(self, query_vector, entry_points, ef, layer):
        """Same widened frontier search as _search_layer, but reading
        neighbors from the CSR arrays via _csr_neighbors instead of the
        dict-based self._layer_graphs. See _search_layer for the full
        explanation of the candidate/found heaps.
        """
        visited = set(entry_points)
        initial_dists = self._distances_to(entry_points, query_vector)
        candidates = list(zip(initial_dists.tolist(), entry_points))
        heapq.heapify(candidates)
        found = [(-d, p) for d, p in candidates]
        heapq.heapify(found)

        while candidates:
            current_dist, current = heapq.heappop(candidates)
            worst_found_dist = -found[0][0]
            if current_dist > worst_found_dist and len(found) >= ef:
                break

            neighbors = [n for n in self._csr_neighbors(layer, current) if n not in visited]
            if not neighbors:
                continue
            visited.update(neighbors)
            neighbor_dists = self._distances_to(neighbors, query_vector)

            for d, neighbor in zip(neighbor_dists.tolist(), neighbors):
                worst_found_dist = -found[0][0]
                if len(found) < ef or d < worst_found_dist:
                    heapq.heappush(candidates, (d, neighbor))
                    heapq.heappush(found, (-d, neighbor))
                    if len(found) > ef:
                        heapq.heappop(found)

        return sorted(((-d, p) for d, p in found), key=lambda pair: pair[0])

    def _search_csr(self, query_vector, k):
        """Same as _search_dict(), but walks the CSR (flat-array) copy of
        the graph instead of the dict-based one. Kept for reference as
        stage 1 of the optimization journey documented in
        OPTIMIZATION.md - not the public API. Use search() instead.
        Building still only ever uses the dict-based graph; this method
        exists purely so we could compare the two and confirm the CSR
        conversion was correct before relying on it for speed.
        """
        if self._entry_point is None:
            return []
        if self._csr_layers is None:
            self._freeze()
        query_vector = np.asarray(query_vector, dtype=np.float64)

        entry = self._entry_point
        for layer in range(self._top_level, 0, -1):
            entry = self._greedy_walk_csr(query_vector, entry, layer)

        ef = max(self.ef_search, k)
        found = self._search_layer_csr(query_vector, [entry], ef, 0)

        best = found[:k]
        return [(self._labels[idx], math.sqrt(sq_dist)) for sq_dist, idx in best]

    # ------------------------------------------------------------------
    # Array-based frontier search (stage 2), on top of the CSR graph
    # ------------------------------------------------------------------
    #
    # _search_layer_csr above still tracks "visited" with a Python set
    # and the candidate/found frontier with heapq - both are Python
    # objects Numba can't compile. This stage swaps those two pieces for
    # flat NumPy arrays: visited becomes a boolean array indexed by
    # point number, and the candidate/found heaps become the array-based
    # _min_heap_*/_max_heap_* functions above. The graph reads (CSR,
    # via _csr_neighbors) and the greedy walk above layer 0 are already
    # array-friendly, so they're reused unchanged - this stage only
    # touches the layer-0 frontier search.

    def _search_layer_csr_arrays(self, query_vector, entry_points, ef, layer):
        """Same widened frontier search as _search_layer_csr, but with
        visited tracked as a boolean NumPy array (instead of a Python
        set) and the candidate/found frontier tracked as array-based
        binary heaps (instead of heapq lists-of-tuples). Same algorithm,
        same results - just data structures Numba will be able to
        compile in the next stage.
        """
        num_points = self._count

        # visited[node] is True once node has been added to the
        # candidate frontier, so we never consider it a second time.
        visited = np.zeros(num_points, dtype=np.bool_)
        for idx in entry_points:
            visited[idx] = True

        initial_dists = self._distances_to(entry_points, query_vector)

        # candidates: min-heap of nodes still worth exploring. A node is
        # only ever pushed once (visited prevents duplicates), so
        # num_points slots is always enough room, however far the
        # search spreads.
        cand_dists = np.empty(num_points, dtype=np.float64)
        cand_idxs = np.empty(num_points, dtype=np.int64)
        cand_size = 0
        for d, idx in zip(initial_dists.tolist(), entry_points):
            cand_size = _min_heap_push(cand_dists, cand_idxs, cand_size, d, idx)

        # found: max-heap of the ef best results seen so far. We never
        # let it grow past ef (see the pop-when-full logic below), so
        # ef + 1 slots is always enough room.
        found_dists = np.empty(ef + 1, dtype=np.float64)
        found_idxs = np.empty(ef + 1, dtype=np.int64)
        found_size = 0
        for d, idx in zip(initial_dists.tolist(), entry_points):
            found_size = _max_heap_push(found_dists, found_idxs, found_size, d, idx)
            if found_size > ef:
                _, _, found_size = _max_heap_pop(found_dists, found_idxs, found_size)

        while cand_size > 0:
            current_dist, current, cand_size = _min_heap_pop(cand_dists, cand_idxs, cand_size)
            worst_found_dist = found_dists[0] if found_size > 0 else float("inf")
            if current_dist > worst_found_dist and found_size >= ef:
                # Nothing left to explore could possibly beat our worst
                # kept result, and we already have enough of them - stop.
                break

            neighbors = [n for n in self._csr_neighbors(layer, current) if not visited[n]]
            if not neighbors:
                continue
            for n in neighbors:
                visited[n] = True
            neighbor_dists = self._distances_to(neighbors, query_vector)

            for d, neighbor in zip(neighbor_dists.tolist(), neighbors):
                worst_found_dist = found_dists[0] if found_size > 0 else float("inf")
                if found_size < ef or d < worst_found_dist:
                    cand_size = _min_heap_push(cand_dists, cand_idxs, cand_size, d, neighbor)
                    found_size = _max_heap_push(found_dists, found_idxs, found_size, d, neighbor)
                    if found_size > ef:
                        _, _, found_size = _max_heap_pop(found_dists, found_idxs, found_size)

        order = np.argsort(found_dists[:found_size])
        return [(float(found_dists[i]), int(found_idxs[i])) for i in order]

    def _search_csr_arrays(self, query_vector, k):
        """Same as _search_csr(), but the layer-0 frontier search uses
        flat NumPy arrays (_search_layer_csr_arrays) instead of a Python
        set and heapq. Kept for reference as stage 2 of the optimization
        journey documented in OPTIMIZATION.md - not the public API. Use
        search() instead. This stage was deliberately the *slowest* of
        the four search implementations (hand-rolled heaps in
        interpreted Python lose to Python's C-implemented heapq); it
        exists to prove the array-based logic was correct before
        compiling it in search().
        """
        if self._entry_point is None:
            return []
        if self._csr_layers is None:
            self._freeze()
        query_vector = np.asarray(query_vector, dtype=np.float64)

        entry = self._entry_point
        for layer in range(self._top_level, 0, -1):
            entry = self._greedy_walk_csr(query_vector, entry, layer)

        ef = max(self.ef_search, k)
        found = self._search_layer_csr_arrays(query_vector, [entry], ef, 0)

        best = found[:k]
        return [(self._labels[idx], math.sqrt(sq_dist)) for sq_dist, idx in best]

    # ------------------------------------------------------------------
    # search() - the public API (stage 3: compiled layer-0 search)
    # ------------------------------------------------------------------
    #
    # _search_csr_arrays proved the array-based frontier search (visited
    # array + array-heaps) gives identical results to the original
    # dict/heapq version. This is the payoff: that exact logic, compiled
    # - see _search_layer0_njit above - with @njit. Only layer 0 is
    # compiled: the upper-layer greedy walk still runs in plain Python,
    # since profiling showed layer 0's wide frontier search (not the
    # upper-layer walk) is where almost all of search time goes.
    #
    # This is the method callers should use. The three methods above it
    # (_search_dict, _search_csr, _search_csr_arrays) are earlier,
    # slower implementations kept only as a correctness-verified record
    # of how this one was arrived at - see OPTIMIZATION.md.

    def search(self, query_vector, k):
        """Return the k nearest (label, distance) pairs to query_vector,
        closest first. This is the primary, public search method - the
        Numba-compiled path, and the fastest of the four search
        implementations in this file (see OPTIMIZATION.md for how it
        got that way).

        The layer-0 frontier search runs as compiled machine code via
        the standalone _search_layer0_njit function above, instead of as
        a Python loop. The upper-layer greedy walk (layers above 0)
        still runs in plain Python - only layer 0, the hot path, is
        compiled.
        """
        if self._entry_point is None:
            return []
        if self._csr_layers is None:
            self._freeze()
        query_vector = np.ascontiguousarray(np.asarray(query_vector, dtype=np.float64))

        entry = self._entry_point
        for layer in range(self._top_level, 0, -1):
            entry = self._greedy_walk_csr(query_vector, entry, layer)

        ef = max(self.ef_search, k)
        offsets, neighbors = self._csr_layers[0]

        # @njit functions can't take Python objects (self, dicts, lists)
        # as arguments - only flat arrays and plain scalars - so
        # everything the compiled function needs gets unpacked out of
        # self and forced into the exact dtypes it expects right here,
        # rather than trusting they already happen to be that way.
        vectors = np.ascontiguousarray(self._vectors, dtype=np.float64)
        offsets = np.ascontiguousarray(offsets, dtype=np.int64)
        neighbors = np.ascontiguousarray(neighbors, dtype=np.int64)

        result_idxs, result_dists = _search_layer0_njit(
            vectors,
            offsets,
            neighbors,
            query_vector,
            int(entry),
            int(ef),
            int(k),
            int(self._count),
        )

        # result_dists holds *squared* distances - only now, for the
        # results we actually hand back, do we pay for the square root.
        return [
            (self._labels[int(idx)], math.sqrt(float(dist)))
            for idx, dist in zip(result_idxs.tolist(), result_dists.tolist())
        ]

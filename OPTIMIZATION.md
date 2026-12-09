# Optimizing Proximo's search: a profiling-driven journey

This documents how Proximo's HNSW search went from *slower than brute-force* to sub-millisecond, and — more importantly — how each step was chosen by **measurement, not intuition**. Three times in this process a plausible-sounding guess about the bottleneck turned out to be wrong, and the profiler corrected it. That's the real lesson here.

The guiding rule throughout: **never optimize what you haven't measured, and prove correctness didn't change after every step.**

## Starting point

A working, correct HNSW index — but the first benchmark was humbling:

| points | HNSW search | speedup vs brute-force | recall |
|-------:|------------:|-----------------------:|-------:|
| 1,000  | slower      | 0.1x                   | 99.5%  |
| 5,000  | slower      | 0.3x                   | 97.2%  |
| 10,000 | slower      | 0.4x                   | 94.9%  |

HNSW was *slower* than brute-force. Recall proved the algorithm was correct (it found ~95%+ of the true nearest neighbors), so the problem was purely speed. Build time was also brutal — ~205s for 10k points, growing faster than linearly.

## Step 1: prove the crossover before optimizing anything

Before touching code, I benchmarked across dataset sizes to understand *when* HNSW is supposed to win. Brute-force search time scaled linearly (9 → 40 → 90 ms), while HNSW search time barely moved — confirming HNSW is a large-scale tool, and the two lines were converging toward a crossover. This framed the whole effort: the goal was to make HNSW win at moderate scale and to fix the build time.

## Step 2: batch the distance math

Reading the code, the obvious suspect was `_distance` being called one point at a time — millions of tiny NumPy calls, each paying NumPy's fixed per-call overhead. Batching the distance calculations (compute all of a node's neighbor distances in one call, like the brute-force baseline does) roughly halved build time and pushed the 10k speedup across 1.0x for the first time.

**But a guess was already wrong here:** I'd predicted `_connect`'s neighbor-trimming would be the next bottleneck. The profiler said otherwise (see step 4).

## Step 3: a wrong guess, caught by the profiler

Before optimizing further, I profiled the build. This is where intuition failed and measurement won:

- The predicted hotspot (`_connect`) was **not** the problem — only ~17% of build time.
- The real hotspot was `_search_layer` at **~81%**, and inside it, `_distances_to` was being called ~600,000 times on small batches.

The diagnosis: batching worked, but ~600k small NumPy calls still drown in fixed per-call overhead. The wall wasn't the math — it was **crossing the Python↔NumPy boundary hundreds of thousands of times.**

## Step 4: prove the wall (einsum)

To confirm the boundary — not the math — was the wall, I swapped `np.sum(diff**2)` for `np.einsum`, a lower-overhead formulation. Result: the *call count* stayed flat and the function's own time barely moved (~1%), while cumulative time dropped ~20% (einsum skips `np.sum`'s generic reduction machinery). Total build: 40s → 36s.

This was the point: **no cleverer NumPy call fixes this.** The cost is the number of boundary crossings, not which function does the math. That justified reaching for Numba.

## Step 5: Numba — compile the distance core

Numba JIT-compiles a Python function into machine code, removing the interpreter overhead for tight numeric loops. Compiling just the squared-distance loop (`@njit`) dropped build time 36s → 28s. The compiled loop itself became essentially free (~3 microseconds/call).

But profiling again showed the bottleneck had simply **moved up a layer**: the distance *math* was now free, but the Python *glue* around it (fancy-indexing to gather neighbor rows, `ascontiguousarray` checks) was the new cost. You can't optimize your way out of boundary overhead by making the fast part faster — eventually you have to remove the boundary.

## Step 6: another wrong guess, caught again

I hypothesized the gather-inside-compiled trick would help *more* as data grew (Python-gather cost scaling with graph density). Profiling at 3k vs 10k **disproved it**: `_distances_to`'s share of build time was flat (~28% → ~26%). The superlinear growth was actually in `_search_layer`'s *own Python bookkeeping* — the heap operations, the unvisited-neighbor filtering, the `len()` calls — all running in the interpreter and scaling worse-than-linearly as the graph densified.

This sharpened the target precisely: **the whole graph-walk loop needed to be compiled, not just the distance calls.** And Numba can't compile a loop that touches Python dicts, sets, or `heapq`.

## Step 7: the staged rewrite (CSR + array traversal + Numba)

To compile the whole loop, every Python object it touched had to become a flat array. This was the highest-risk part, so it was done in **three verified stages**, each proving results were bit-for-bit identical before moving on:

- **Stage 1 — CSR adjacency.** The dict-based graph (`{node: [neighbors]}`) was frozen into two flat arrays: a `neighbors` array concatenating every node's list, and an `offsets` array marking where each node's slice begins. Search rewritten to walk these arrays (still plain Python). Verified: 50/50 queries identical to the dict version.
- **Stage 2 — array traversal state.** The `visited` set became a boolean array; the `heapq` frontier became hand-rolled array-heaps. Still plain Python. Verified: 50/50 identical across all three paths.
  - **This stage was deliberately *slower* than the original** — hand-rolled heaps in interpreted Python can't beat Python's C-implemented `heapq`. That "regression" was the setup: it existed only to get the array-based logic provably correct before compiling it.
- **Stage 3 — compile it.** With everything as flat arrays, the layer-0 search loop was extracted into a standalone `@njit` function. The same logic that was the *slowest* option in stage 2 became the *fastest* by nearly an order of magnitude once compiled.

## Result

| search method | 10k points | notes |
|---|---:|---|
| dict (original) | 1.05 ms/q | the starting point |
| CSR (stage 1) | 1.41 ms/q | plain Python array reads |
| CSR + array-heap (stage 2) | 2.72 ms/q | slowest — the deliberate stepping stone |
| **Numba-compiled (stage 3)** | **0.31 ms/q** | **3.4x faster than the original** |

Search went from slower-than-brute-force to sub-millisecond, provably correct at every step, with a 3.2–4.6x speedup over the original that holds steady across dataset sizes.

## The three lessons

1. **Measure, don't guess.** Three plausible bottleneck guesses were wrong; the profiler corrected all three. Optimizing from intuition would have wasted effort on the wrong code every time.
2. **You can't out-optimize a boundary by speeding up what's inside it.** The distance math was made nearly free, and it barely helped — because the cost was the Python↔compiled crossings, not the math. The fix was to eliminate the crossings (compile the whole loop), which required restructuring the data.
3. **A measured, understood regression can be the right move.** Stage 2 made the code slower on purpose. Watching only that number, you'd revert it. Understanding *why* it was slow — and that compilation would pay it back — turned the slowest version into the fastest.

## What's next

Build time is still the weak point (~78s at 10k), because insertion still runs the uncompiled graph-walk. Compiling the *construction* path is harder than search: building mutates the graph, and CSR is read-optimized / mutation-hostile. That's the next deep-dive — and it deserves its own staged, verified plan.

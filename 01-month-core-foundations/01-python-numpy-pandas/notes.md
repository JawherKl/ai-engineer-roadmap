# Python, NumPy & Pandas — Engineering Notes

## Why this matters for AI Engineering
Models are 10% of the job; data pipelines, feature computation, and evaluation are 90%.
Vectorized NumPy/Pandas code is often 10–100× faster than Python loops and is the substrate of every ML pipeline.

## Core NumPy Concepts
- **ndarray**: homogeneous, contiguous memory block; shape + dtype + strides.
- **Vectorization**: replace loops with array operations (SIMD + C loops).
- **Broadcasting rules**: align shapes from the right; dimensions must be equal or 1.
  - `(n, d) - (d,)` → `(n, d)`
  - `(n, 1) + (1, m)` → `(n, m)`
- **Views vs copies**: slicing returns views; fancy indexing returns copies. Mutating a view mutates the parent.
- **dtype discipline**: `float32` halves memory vs `float64`; use `int32/int16` for counts and IDs where safe.

## Core Pandas Concepts
- **loc vs iloc**: `loc` is label-based (inclusive), `iloc` is positional (exclusive).
- **groupby + transform**: compute group stats and broadcast back to original rows (feature engineering staple).
- **merge**: `how="left"` for feature enrichment; validate row counts with `validate="many_to_one"`.
- **rolling**: time-window features (7-day MA, churn signals).
- **memory**: downcast numerics, convert low-cardinality strings to `category`.

## Anti-Patterns to Avoid
- `for i in range(len(df)): df.iloc[i] = ...` → use vectorized assignments.
- `df.apply(axis=1)` for math → use column arithmetic.
- `inplace=True` chains → prefer explicit reassignment.
- Computing pairwise distances with nested loops → use Gram-matrix trick.

## Performance Mental Model
- Algorithmic complexity > micro-optimizations: O(n) cumsum beats O(n·w) rolling loops.
- Batch operations: prefer `X @ X.T` (BLAS) over per-row dot products.
- Profile before optimizing: `time.perf_counter`, `%timeit` in notebooks.
# 02: Reproduce GEMM through the common declaration

**What to build:** Run standard and permuted GEMM, inspect the graph, and compare the finite phase bound, output tiling and tiny exhaustive evidence.

**Spec:** [05 — Unified interface](../../specs/05-unified-interface.md)

**Blocked by:** [01: Run an ordered declaration through replay](01-common-interface.md).

**Status:** complete. [Exhaustive replay](../../../tests/test_gemm.py) · [phase bounds](../../../tests/test_bounds.py) · [graph checks](../../../tests/test_graphs.py)

- [x] Retain the full 2,520-order histogram and six-word witness independently of the threshold algorithm.
- [x] Preserve the clipped-tile costs, bound 368 versus measured 576, axis permutations, and local DAG excerpts.

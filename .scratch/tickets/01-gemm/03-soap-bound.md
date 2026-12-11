# 03: Derive the single-statement SOAP bound

**What to build:** Derive the GEMM work optimization and I/O bound from the
three access projections, with a citation for the partition argument.

**Spec:** [01 — GEMM](../../specs/01-gemm.md)

**Blocked by:** None.

**Status:** complete. [Derivation, §3](../../../papers/notes/gemm.pdf) · [Projection counts](../../../tests/test_graphs.py) · [Phase bounds](../../../tests/test_bounds.py)

- [x] Check individual projection sizes for rectangular, unequal extents.
- [x] Justify the bound for nonrectangular subcomputations as well as boxes.
- [x] Explain how physical capacity, the partition budget, initial accumulators,
      finite dimensions and the last partial phase enter the traffic statement.

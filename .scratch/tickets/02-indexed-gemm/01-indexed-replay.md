# 01: Replay GEMM from an indexed statement

**What to build:** Describe the accesses once and replay the same arithmetic
with either a standard or a supplied transposed right operand.

**Spec:** [02 — Indexed GEMM](../../specs/02-indexed-gemm.md)

**Blocked by:** None.

**Status:** complete. [Declared maps](../../../src/deinsum/kernels/gemm.py) · [replay checks](../../../tests/test_gemm.py)

- [x] At extents (2,3,5), the projections contain (10,15,6) words; the right
  address at (1,2,4) changes from B[4,2] to T[2,4].
- [x] Both declarations replay against an independent numerical product.
- [x] The original dot-product and GEMM witness tests still pass.

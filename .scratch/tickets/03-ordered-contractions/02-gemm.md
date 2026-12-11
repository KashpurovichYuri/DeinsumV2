# 02: Recover GEMM through the common declaration

**What to build:** Express GEMM through the same declaration and replay used by the next kernel, while preserving existing callers and witnesses.

**Spec:** [03 — Ordered contractions](../../specs/03-ordered-contractions.md)

**Blocked by:** None (can start immediately).

**Status:** complete. [Declaration](../../../src/deinsum/model.py) · [GEMM checks](../../../tests/test_gemm.py) · [projection counts](../../../tests/test_graphs.py)

- [x] Recover the projection sizes and actual operand addresses on unequal extents.
- [x] Replay standard and transposed products; preserve the finite threshold result.
- [x] Provide runnable examples at the declaration interface.

# 02: Recover GEMM through the common declaration

**What to build:** Express GEMM through the same declaration and replay used by the next kernel, while preserving existing callers and witnesses.

**Blocked by:** None (can start immediately).

**Status:** complete. [Declaration](../../../contractions/model.py) · [GEMM checks](../../../tests/test_contractions.py)

- [x] Recover the projection sizes and actual operand addresses on unequal extents.
- [x] Replay standard and transposed products; preserve the finite threshold result.
- [x] Provide runnable examples at the declaration interface.

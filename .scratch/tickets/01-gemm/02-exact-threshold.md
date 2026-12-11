# 02: Establish the exact GEMM threshold

**What to build:** Find and explain the least capacity for 12 transfers on the
2-by-2 product. The mathematical argument and finite search must stand alone.

**Spec:** [01 — GEMM](../../specs/01-gemm.md)

**Blocked by:** [01: Replay a length-two dot product](01-dot-replay.md) for witness verification.

**Status:** complete. [Proof, §§1–2](../../../papers/notes/gemm.pdf) · [Search](../../../src/deinsum/exact.py)

- [x] Prove necessity for all legal interleavings and give an attaining order.
- [x] Search all 2,520 orders; justify how each order's peak is determined.
- [x] Replay the returned witness and check peak, eight reads, four stores and output.

# 04: Compare the bound with an executable schedule

**What to build:** Replay a schedule motivated by the symbolic derivation and
compare the prediction, the observed traffic and the exact threshold.

**Spec:** [01 — GEMM](../../specs/01-gemm.md)

**Blocked by:** [02: Exact threshold](02-exact-threshold.md) and [03: SOAP bound](03-soap-bound.md).

**Status:** complete. [Comparison, §4](../../../papers/notes/gemm.pdf) · [Executable schedule](../../../src/deinsum/kernels/gemm.py)

- [x] Give the schedule and its valid capacity range.
- [x] Explain any gap between its traffic, the lower bound and the exact result.
- [x] Produce a short GEMM note with a figure tied to the derivation or witness.

# 02: Derive a single-statement bound and an executable tile

**What to build:** Use the same [analysis and replay interface](../../specs/07-analyze-io.md#public-interface) to derive a phase proof and candidate from declared accesses. Use the [upstream GEMM comparison](../06-upstream-soap/01-gemm.md) to identify reusable logic.

**Spec:** [07 — Analyze I/O](../../specs/07-analyze-io.md)

**Blocked by:** [01 — Report and fallback](01-report-and-fallback.md).

**Status:** blocked

- [ ] Derive GEMM's half-weight cover and continuous budget `X=3S` from incidence, including after relabeling indices or transposing a supplied input. At size eight and `S=8`, recover at least the known bound of 368, and take the strongest integer budget, which gives 374 at `X=19`; the independent 576-transfer schedule bounds it from above.
- [ ] Turn a derived tile into ordered updates and moves, including a clipped rectangular edge; verify the numerical result, traffic and peak by replay. No example-specific tiler is selected by the caller or by matching a kernel name.
- [ ] Handle a cover exponent of one and overlapping operand addresses without an invalid budget or double counting. Where the proof stops, return the justified floor with its reason and a feasible candidate.

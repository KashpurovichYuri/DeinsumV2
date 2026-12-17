# 02: Derive a single-statement bound and an executable tile

**What to build:** Use the same [analysis and replay interface](../../specs/08-analyze-io.md#public-interface) to derive a phase proof and candidate from declared accesses. Use the [upstream GEMM comparison](../06-upstream-soap/01-gemm.md) to identify reusable logic.

**Spec:** [08 — Analyze I/O](../../specs/08-analyze-io.md)

**Blocked by:** [01 — Report and fallback](01-report-and-fallback.md).

**Status:** blocked by [01 — Report and fallback](01-report-and-fallback.md), which is ready.

- [ ] Derive GEMM's half-weight cover and continuous budget `X=3S` from incidence, including after relabeling indices or transposing a supplied input. At size eight and `S=8`, recover at least the known bound of 368, and take the strongest integer budget, which gives 374 at `X=19`; the independent 576-transfer schedule bounds it from above.
- [ ] Turn a derived tile into ordered updates and moves, including a clipped rectangular edge; verify the numerical result, traffic and peak by replay. No example-specific tiler is selected by the caller or by matching a kernel name.
- [ ] Handle a cover exponent of one and overlapping operand addresses without an invalid budget or double counting. Where the proof stops, return the justified floor with its reason, and a feasible candidate or the structured no-fit outcome.
- [ ] Return rational weights, charge premises, exact work caps and a justified stopping criterion for integer `X`. The scan of 07 is linear in the budget: 0.08 seconds at 8⁴, 22 at 64⁴ and 142 at 128⁴, with the best budgets 22 and 19 at each size. Choose a criterion that stops earlier and say why no better budget lies past it. Keep the continuous reference (or reason for no attained tile) separate from the finite certificate. Verify an unfamiliar small case where the phase term exceeds compulsory traffic.
- [ ] On request compare a documented finite neighbourhood of integer boxes by traffic, then peak, then executed updates, then stable order, with a span per tensor among the parameters: the winners of 07 at `S=8` and `S=9` are a 4×1 box with `w` held for one step. Include the legal `2×2` output box with 576 transfers for size-eight GEMM at `S=8`; report the winner as best **in the supplied family**. Compare to independent numerical replay, including after relabeling/permutation. Decide whether `box_updates` keeps its `within_step` parameter, which no schedule of the package uses.

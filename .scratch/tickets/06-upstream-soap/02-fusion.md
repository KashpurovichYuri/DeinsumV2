# 02: Reproduce the upstream fusion comparison

**What to build:** A comparison of separate and grouped statements for the fixed two-statement program in [spec 06](../../specs/06-upstream-soap.md).

**Spec:** [06 — Upstream SOAP](../../specs/06-upstream-soap.md)

**Blocked by:** [01 — Reproduce upstream GEMM](01-gemm.md) for the pinned environment and result capture.

**Status:** [remote analysis returned](../../../repro/upstream-soap/observed/fusion-open/summary.md); verify the refreshed record in [06/04](04-close-remote-evidence.md).

The five direct returns gave intensity one without a solver reply. There is no requirement to store `h` just because the two statements were selected separately. At size eight the selected expression evaluates to 576; immediate consumption at `S=19` replays at 528 reads + 8 writes = 536. This rules out using that selected expression as a finite all-orders lower bound in our model.

- [ ] Supply the reproducible input and command. Record candidate and selected groups, actual expressions, solver exchange or direct return, costs and any tiles. Identify how the intermediate enters or leaves each group.
- [ ] Explain which arguments carry over to ordered scalar interleavings. Compare against the independent 14-transfer witness at six words without interpreting a grouping as a scalar execution order.

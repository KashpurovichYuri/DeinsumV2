# 02: Reproduce the upstream fusion comparison

**What to build:** A comparison of separate and grouped statements for the fixed two-statement program in [spec 06](../../specs/06-upstream-soap.md).

**Spec:** [06 — Upstream SOAP](../../specs/06-upstream-soap.md)

**Blocked by:** [01 — Reproduce upstream GEMM](01-gemm.md) for the pinned environment and result capture.

**Status:** blocked

- [ ] Supply the reproducible input and command. Record candidate and selected groups, actual expressions, solver exchange or direct return, costs and any tiles. Identify how the intermediate enters or leaves each group.
- [ ] Explain which arguments carry over to ordered scalar interleavings. Compare against the independent 14-transfer witness at six words without interpreting a grouping as a scalar execution order.

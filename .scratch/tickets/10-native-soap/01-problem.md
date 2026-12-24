# 10/01: Derive the SOAP problem from one declaration

**What to build:** Inspect a statement's or fused group's work, data and
constraints through the existing report. [Spec 10](../../specs/10-native-soap.md).

**Blocked by:** [09/09](../09-analysis-and-ri/09-dace-decisions.md), [09/14](../09-analysis-and-ri/14-proof-selection.md).

**Status:** ready-for-agent

- [ ] Recover GEMM and fused MTTKRP from declared accesses, including output projection and the distinction between consumer and total prescribed work. Preserve direct-return branches.
- [ ] Reproduce the input-only countercheck at `X=20`. Preserve semantic data alongside the pinned simplification.
- [ ] Check relabelling, batched GEMM, a chain and an alias. Refuse unresolved overlap for this optimization while retaining applicable independent counts.

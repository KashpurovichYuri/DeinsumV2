# 03: Reproduce upstream MTTKRP on the fixed product path

**What to build:** A rerunnable comparison of upstream's grouped MTTKRP optimization, Deinsum Fig. 4, and the sequential proofs in [spec 06](../../specs/06-upstream-soap.md).

**Spec:** [06 — Upstream SOAP](../../specs/06-upstream-soap.md)

**Blocked by:** [01 — Reproduce upstream GEMM](01-gemm.md) for the pinned environment and result capture.

**Status:** blocked

- [ ] Verify the actual producer–consumer path and record the command, groups, work, data budget, solver exchange or direct return, cost and proposed dimensions. Determine from the run whether the output projection is present.
- [ ] Explain which results survive a phase cut across consumers of one product. Compare the sequential bounds 1,488 and 2,368 at `S=8, X=20`, then 2,464 at `X=24`. Link the observations and identify any sequential proof still required.

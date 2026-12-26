# 10/02: Solve a continuous tile and its first finite constraints

**What to build:** Derive an optimal shape or a justified enclosure for the
supported [rectangular problems](../../specs/10-native-soap.md#three-questions-about-the-same-data).

**Blocked by:** [10/01](01-problem.md).

**Status:** superseded on 2026-12-26; before that, ready-for-agent

**Superseded 2026-12-26.** The [engine plan](../../plans/soap-engine.md#tickets) reorders this work after its fundamentals; none of it has started. It is to be rewritten from the plan.

- [ ] Recover the unconstrained GEMM and fused MTTKRP equality cases, including `X*=5S/2` and `ρ=S^(2/3)/3` for the latter. Verify the constant independently of the cover exponent.
- [ ] Resolve a binding finite extent, a subunit side and a saturated instance. Check feasible shapes and upper certificates against small exhaustive rectangles. Do not equate clipping with constrained optimization.
- [ ] Separate an attainable rectangle, an arbitrary-set work cap and an unverified solver suggestion. Show which evidence survives when a shape cannot be certified.

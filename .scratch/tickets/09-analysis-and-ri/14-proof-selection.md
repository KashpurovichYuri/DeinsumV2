# 09/14: Select compatible proofs without knowing their method

**What to build:** Let the same [report](../../specs/09-analysis-and-ri.md#core-decisions)
select SOAP phase and residence bounds on one declaration.

**Blocked by:** [09/03](03-baseline.md), [09/09](09-dace-decisions.md), [RI-02](../09-ri-sequences/02-threshold-of-ri-tj.md).

**Status:** absorbed on 2026-12-26 into the engine plan; before that, ready-for-agent

**Absorbed 2026-12-26.** Proof selection by scope is the engine plan's [program-level accounting](../../plans/soap-engine.md#tickets), without the RI dependency.

- [ ] Demonstrate two actual methods, separately and together. Below a proved threshold, integrality alone gives at least `Q₀+1` at feasible capacities. Verify the structural premise; a scoped-out method cannot win.
- [ ] Preserve provenance, proof kind, arithmetic, metric, direction, applicability and reason. Compare compatible traffic bounds by maximum and work caps for the same budget and class by minimum. Refuse mismatched scopes and malformed evidence.
- [ ] Changing the cover proposer does not change method selection rules. Failure of an optional method preserves the independent fallback; a rejected certificate never becomes trusted. Test the standard-library path and a renamed program.
- [ ] Keep ordinary report construction independent of order enumeration and numerical values. Link both method results, a trace-specific premise and the comparison with the frozen controls.

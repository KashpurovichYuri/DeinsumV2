# 10/05: Compare the native method with pinned requests

**What to build:** Explain what changes when the mathematical method,
solver or graph changes. [Spec 10](../../specs/10-native-soap.md).

**Blocked by:** [09/16](../09-analysis-and-ri/16-comparison.md), [10/03](03-inverse.md), [10/04](04-finite.md).

**Status:** superseded on 2026-12-26; before that, ready-for-agent

**Superseded 2026-12-26.** The [engine plan](../../plans/soap-engine.md#tickets) reorders this work after its fundamentals; none of it has started. It is to be rewritten from the plan.

- [ ] Match U0–U2 requests to declarations and compare branch, objective, data, work, tile, intensity and leading term. Name mismatches due to path, aliasing, simplification, solver or execution class.
- [ ] Exercise the standard-library method and a second proposer on the same problem, then a different proof with the same selection logic. Reject an invalid proposal. Record fallback and any missing solver.
- [ ] Link independent arithmetic, suite runs and a pinned review. State which cases support inversion, finite counts and tile generation separately.

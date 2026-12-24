# 09/13: Test sharp subthreshold traffic for three auxiliaries

**What to build:** Resolve the [RI-TJ excess proposal](../../specs/09-ri-sequences.md#residence-arguments-to-review)
separately from general exchange thresholds.

**Blocked by:** [RI-02](../09-ri-sequences/02-threshold-of-ri-tj.md).

**Status:** ready-for-agent · research

- [ ] For `a=3` and `2q+2 ≤ S ≤ 3q+1`, audit the missing-word argument for `Q ≥ 5q + (3q+1−S)`. Count distinct extra transfers at a cut in arbitrary traces, including spills, rather than assuming compulsory traffic.
- [ ] Supply a matching slab order dropping and reloading selected D words. Include both endpoints, internal capacities, signed reference outputs and an explicit live-set count.
- [ ] Review each recomputation scope separately. Publish only supported ranges and rules with a replay witness, retaining counterexamples or unresolved gaps for [RI-06](../09-ri-sequences/06-excess-below-the-transformed-thresholds.md).

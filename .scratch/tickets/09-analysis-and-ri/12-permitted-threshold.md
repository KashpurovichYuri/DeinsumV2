# 09/12: Test the RI-TJ cut under recomputation

**What to build:** Determine whether the strict result extends to every
permitted pass of the intermediate. [Cut to review](../../specs/09-ri-sequences.md#residence-arguments-to-review).

**Blocked by:** [RI-02](../09-ri-sequences/02-threshold-of-ri-tj.md).

**Status:** ready-for-agent · research

- [ ] Check the second **distinct** first completion argument for `a≥2`, including arbitrary partial or abandoned passes, out-of-order slab completions and unit extents. Treat `a=1` separately.
- [ ] Give an independently reviewed necessity proof under the stated rule, or a counterexample or precise gap. Test renamed axes and invalidate the premise by changing a use.
- [ ] If certified, replay the attaining order with signed data under both rules and expose only checked scopes; otherwise leave the permitted threshold unknown. Link proof, certificate and evidence.

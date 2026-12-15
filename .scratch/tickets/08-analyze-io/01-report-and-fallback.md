# 01: Analyze an unfamiliar declaration and replay a fallback

**What to build:** The smallest complete [spec 08](../../specs/08-analyze-io.md) interaction: give `analyze_io` an ordered `Program`, capacity and optional recomputation rule, inspect the compulsory floor, request a trace, and replay it.

**Spec:** [08 — Analyze I/O](../../specs/08-analyze-io.md)

**Blocked by:** [06/04 — Verified upstream records](../06-upstream-soap/04-close-remote-evidence.md) and the milestone review of [07 — Recomputation](../../specs/07-recomputation.md).

**Status:** blocked

- [ ] Derive the SDG from the declaration. Explain the compulsory-only result and fallback using declared names. Obtaining the symbolic report needs neither scalar enumeration nor inputs.
- [ ] For the [weighted-sum example](../../../README.md#planned-automatic-io-analysis), request a fresh candidate and check its result and peak by independent replay. Preserve ordered reductions and final stores when the fallback releases and reloads words. Distinguish an infeasible capacity, the absence of a fitting candidate, and the absence of a stronger proof.
- [ ] At `S=5` obtain `score=15`, `peak ≤ 5` and `12 ≤ lower_bound ≤ traffic`. Check that repeated requests produce fresh traces with identical results. Test `False`, the default and a mapping; the report retains the effective rule even if the caller changes the original mapping.
- [ ] Return a plain-data compulsory certificate; asking only for the report on large extents must not enumerate points, traces or numerical inputs. A feasible capacity where this generator misses is a different result from one below a required update's distinct-word count. Report which words caused a failure of the fixed release policy.

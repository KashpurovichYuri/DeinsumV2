# 01: Analyze an unfamiliar declaration and replay a fallback

**What to build:** The smallest complete [spec 07](../../specs/07-analyze-io.md) interaction: give `analyze_io` an ordered `Program` and capacity, inspect the compulsory floor, request a trace, and replay it.

**Spec:** [07 — Analyze I/O](../../specs/07-analyze-io.md)

**Blocked by:** The [upstream fusion](../06-upstream-soap/02-fusion.md) and [MTTKRP](../06-upstream-soap/03-mttkrp.md) comparisons, both of which depend on [GEMM](../06-upstream-soap/01-gemm.md).

**Status:** blocked

- [ ] Derive the SDG from the declaration. Explain the compulsory-only result and fallback using declared names. Obtaining the symbolic report needs neither scalar enumeration nor inputs.
- [ ] For the [weighted-sum example](../../../README.md#planned-automatic-io-analysis), request a fresh candidate and check its result and peak by independent replay. Preserve ordered reductions and final stores when the fallback releases and reloads words. Distinguish an infeasible capacity, the absence of a fitting candidate, and the absence of a stronger proof.

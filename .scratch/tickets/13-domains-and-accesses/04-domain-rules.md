# 04: Domain rules

**What to build:** Let each loop of a statement run between bounds that may depend on the
loops around it and on the extents, so a triangle, a trailing square, an uneven split and a
window are declared and not enumerated; and let points, work, an address's chain of versions
and the producer of a version be answered without visiting updates.

**Spec:** [13 — Declare general statements](../../specs/13-domains-and-accesses.md), the domain rule row and the decisions on work and chains.

**Reading first:** the pin's ranges and access offsets (`update_ranges`, `_get_SSA_dim`, `AccessParams` in the pin's `soap.py` and `sdg.py`), reviewed with `code-review`'s two axes against the paper's §3 before implementation, as the [plan directs](../../plans/soap-engine.md#reviewing-the-pin-before-an-interface-is-settled); its adopt, adapt or replace lines are cited in the decisions.

**Blocked by:** [03 — Components with offsets and several operands](03-components-and-operands.md).

**Status:** ready-for-agent

- [ ] A domain rule gives each axis a lower and an upper bound, each an integer, an extent, an outer axis, or a sum of such terms with an integer constant; without a rule an axis runs from zero to its extent. A bound naming its own axis or an inner one is refused as not a loop nest, naming the axis. The spelling is this ticket's to settle and record.
- [ ] Control, TRMM: `C[i,j] = Σ_{k≤i} A[i,k]·B[k,j]`; the chain of `C[i,j]` has `i+1` steps, `producer(word, step)` inverts it, and work is `|j|·N(N+1)/2`, all compared with plain loops at small extents.
- [ ] Controls of the boundary: the triangular sum `s[i] = Σ_{j≤i} a[i,j]·b[j]`, work `N(N+1)/2`; the uneven split `j < i + w` with `w` an extent, work `Σᵢ min(i+w, N)`; an empty inner domain, `j < i − 2`, whose first addresses have a chain of no updates, keep version 0 and are still stored as outputs; and a window, the three-tap filter `O[i] = k₋₁·I[i−1] + k₀·I[i] + k₁·I[i+1]` for `0 < i < N − 1`, where the rule is what keeps every access inside `I` and the same accesses without it are refused.
- [ ] Nothing above visits an update to answer: `work_of`, `reduction_step` and `producer` return at extents of a thousand as fast as at four, and `points` yields lazily; a test shows it.
- [ ] `analyze_io` on each control returns the compulsory floor and a reason naming the ruled domain for the capacity term.
- [ ] Every existing test passes unchanged; the three module commands print the same numbers.

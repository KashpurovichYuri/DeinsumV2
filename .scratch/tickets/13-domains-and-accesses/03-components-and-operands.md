# 03: Components with offsets and several operands

**What to build:** Let an access carry integer offsets and a statement read any number of
operands, each a component, with the function it applies. A filter with fixed taps, the paper's
Figure 2 `St1` and SYMM declare, enumerate and replay through the same `Program` as a GEMM.
The spelling of the general statement is this ticket's to settle and record.

**Spec:** [13 — Declare general statements](../../specs/13-domains-and-accesses.md), the interface rows for `Access`, the general statement and shapes.

**Blocked by:** [02 — Sources as versions and the in-place start](02-sources-as-versions.md).

**Status:** ready-for-agent

- [ ] `Access(name, axes, offsets=(0, …))` adds one integer offset per tensor dimension to the selected coordinate; no offsets is the access every declaration uses today. An offset that is not integral or has the wrong arity is refused, naming the rule.
- [ ] The general statement form declares one output access, any number of operand components in order and the reduction axes, with the optional `function(previous, *operands)` that numerical replay applies, `start` as in 02, and a rectangular domain by default. The shape of an array that some access offsets is stated once by the caller and every access of that array must fit it; an access that leaves its array at any point of the domain is refused, naming the access, without visiting updates.
- [ ] Control, a filter with fixed taps: `O[i] = k₀·I[i] + k₁·I[i+1]`, the two taps scalar inputs, over the extent `i < N − 1` stated by the caller, so that every access lands inside `I`; `sources` gives each component's `Word`; the widest update is over the distinct words of all components; `incidence` has a row per component and `symbolic_graph` an edge per component. Statement order replays with values against a plain-loop reference and the counts are stated in the test. The same accesses over the full extent `i < N` are refused, since `I[i+1]` leaves `I` at `i = N − 1`; the three-tap interior filter waits for 04's ruled domain.
- [ ] A kernel read as a tensor, Example 6's `O[…] += I[…+a,…]·K[a,…]` with `a` a loop variable, is refused with a reason naming a linear access and the projections' §5.3 rule: it is not a coordinate selection plus a constant, and it is that milestone's control.
- [ ] Control, four operands: Figure 2's `St1`, `C[i,j] = (A[i]+A[i+1])·(B[j]+B[j+1])`, with its function and no reduction, and SYMM, `C[i,j] += A[i,k]·B[k,j] + B[i,k]·A[k,j]`; each replays in statement order against a plain-loop reference. Numerical replay without a function refuses, naming the statement; value-free replay counts.
- [ ] Control, a refusal: the paper's stencil read `A[i−1,t]` on a rectangular domain in `i` is refused, since at `i = 0` it leaves `A`; the same access on Example 1's domain is not, which waits for 05.
- [ ] `analyze_io` on each control returns the compulsory floor and a reason naming offsets or several operands for the capacity term; never an exception and never a term without a certificate.
- [ ] Every existing test passes unchanged; the three module commands print the same numbers.

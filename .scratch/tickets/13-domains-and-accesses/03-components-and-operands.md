# 03: Components with offsets and several operands

**What to build:** Let an access carry integer offsets and a statement read any number of
operands, each a component, with the function it applies. A filter with fixed taps, the paper's
Figure 2 `St1` and SYMM declare, enumerate and replay through the same `Program` as a GEMM.
The spelling of the general statement is this ticket's to settle and record.

**Spec:** [13 — Declare general statements](../../specs/13-domains-and-accesses.md), the interface rows for `Access`, the general statement and shapes.

**Blocked by:** [02 — Sources as versions and the update in place](02-sources-as-versions.md).

**Status:** ready-for-agent

- [ ] `Access(name, axes, offsets=(0, …))` adds one integer offset per tensor dimension to the selected coordinate; no offsets is the access every declaration uses today. An offset that is not integral or has the wrong arity is refused, naming the rule.
- [ ] The general form of `Statement`, by keywords, declares one output access, any number of operand components in order and the reduction axes, with the optional `function(*operands)`, and a rectangular domain by default. Without a function the statement is the n-ary multiply–accumulate, so the positional form is unchanged and is its two-operand case; with a function it assigns unless the output's address is among the operands, and a reduction that neither accumulates nor lists its output is refused, naming the rule. The general form assigns: it reads the address it writes only when that address is among its operands, and a reduction whose output no operand reads is refused, naming the rule. The shape of an array that some access offsets is stated once by the caller and every access of that array must fit it; an access that leaves its array at any point of the domain is refused, naming the access, without visiting updates. The spelling is this ticket's to settle and record.
- [ ] Two renames, decided with the user on 2026-12-26: `widest_update` becomes `update_with_most_words` as it is generalised here, and `schedule_in_statement_order` becomes `trace_in_statement_order`, the old name kept as an alias until the milestone's review, with a plainer spelling for its release flag; the README and the notes' programs use the new names.
- [ ] Control, a filter with fixed taps: `O[i] = k₀·I[i] + k₁·I[i+1]`, the two taps scalar inputs, over the extent `i < N − 1` stated by the caller, so that every access lands inside `I`; `sources` gives each component's `Word`; the update with the most words is over the distinct words of all components; `incidence` has a row per component and `symbolic_graph` an edge per component. Statement order replays with values against a plain-loop reference and the counts are stated in the test. The same accesses over the full extent `i < N` are refused, since `I[i+1]` leaves `I` at `i = N − 1`; the three-tap interior filter waits for 04's ruled domain.
- [ ] A kernel read as a tensor, Example 6's `O[…] += I[…+a,…]·K[a,…]` with `a` a loop variable, cannot be declared: an access is a coordinate selection plus constants, so there is nothing to write and nothing to refuse. The README says so and names the projections' §5.3 rule as the way in; that rule is the projections' control.
- [ ] Control, four operands: Figure 2's `St1`, `C[i,j] = (A[i]+A[i+1])·(B[j]+B[j+1])`, with its function and no reduction, and SYMM, `C[i,j] += A[i,k]·B[k,j] + B[i,k]·A[k,j]` with `C[i,j]` among its operands; each replays in statement order against a plain-loop reference. Value-free replay counts the same.
- [ ] Control, a refusal: the paper's stencil read `A[i−1,t]` on a rectangular domain in `i` is refused, since at `i = 0` it leaves `A`; the same access on Example 1's domain is not, which waits for 05.
- [ ] `analyze_io` on each control returns the compulsory floor and a reason naming offsets or several operands for the capacity term; never an exception and never a term without a certificate.
- [ ] Every existing test passes unchanged; the three module commands print the same numbers.

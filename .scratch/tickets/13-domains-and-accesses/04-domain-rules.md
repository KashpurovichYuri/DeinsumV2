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
- [ ] The size of an access's image over the domain, exactly: for a rectangular access the extent per dimension, and for a ruled domain the count of distinct addresses read, as `N(N+1)/2` for the triangle `k < i` of a dense array, by a formula in the extents wherever the affine structure gives one and by enumeration where none is found, which is then said. The compulsory floor sums images, so a program reading a triangle of a dense array is not charged the whole array; compared with enumeration on the controls.
- [ ] Nothing above visits an update to answer: `work_of`, `reduction_step` and `producer` return at extents of a thousand as fast as at four, and `points` yields lazily; a test shows it.
- [ ] `analyze_io` on each control returns the compulsory floor and a reason naming the ruled domain for the capacity term.
- [ ] Every existing test passes unchanged; the three module commands print the same numbers.

## Reading of the pin before implementation, 2026-12-27

Two fresh read-only reviewers read the pinned estimator's ranges, offsets and
SSA dimensions, one against the paper's §3, §4.2–4.3 and §5, one against the
smell baseline alone; the probes they ran are named where a fact is executed.
The full reports went to the main agent; this holds what the decisions cite.

**Scope.** The pin's only front end, `sdfg_gen` (`einsum_to_sdfg.py:207-219`),
never builds a dependent range, a nonzero offset or a second base access:
every range is `(0, S_k − 1, 1)` and every memlet a bare coordinate list
(executed). So everything below was probed on hand-built SDFGs.

**Domains that depend on outer loops.**

- *Adapt:* `count_V` sums the domain exactly by nested sums over the bounds
  (`soap.py:713-722`): Example 1 `(T−1)(N−T)`, LU `N(N−1)(2N−1)/6`,
  `k < j ≤ i` `(N³−N)/6`, all executed. Our `work_of` reproduces those numbers
  exactly, in the standard library.
- *Adapt as a check, not a reordering:* `update_ranges` emits a loop once its
  bounds name no unemitted loop variable (`soap.py:446-467`); we declare the
  loop order, so the same test refuses a bound that names its own or a later
  axis, and a cycle is an error, where the pin's loop hangs (executed).
- *Replace:* its inclusive `(variable, start, end)` triple without a step
  (`:465`), read positionally everywhere, a step of −1 recorded wrongly and the
  statement then dropped silently (`:459-461`, executed); `calculate_H_size`'s
  product of the loop symbols, the bounding box (`:497`); `init_decomposition`,
  which raises on an extent still holding an outer variable (`:339`, executed)
  and partitions `[0, extent)` ignoring a nonzero start (`:418-420`, executed);
  `_get_outer_memlet`'s cutting of a loop-dependent slice bound to 0
  (`sdg.py:816-835`). Our rule: per axis, in the declared order, a half-open
  `lo ≤ x < hi` with affine bounds, as the paper's Python ranges are.
- *Check:* for each control the closed-form work equals the point count at
  small extents and the pin's values above; a bound naming a later axis is
  refused.

**Offsets.**

- *Adapt:* the pin's formula is the paper's. Per base access
  `∏(vars_i − |t_i| + 1)`, then `2∏vars − ` that, then less `∏vars` for an
  accumulator (`soap.py:661-667`) is (4) and (6) identically; `A[i+1]` with
  `A[i+2]` is charged `i + 1`, the true union (executed).
- *Adapt by adding what it omits:* the output's translation is never merged,
  so Example 1's data is `i + 2t` where the paper's is `2i + 2t − 2` and its
  stencil bound is half the paper's (executed); no side condition, where (4)
  is false with three or more saturated dimensions and `simplify_dom_size`
  drops the negative terms the wrong way; components outside coordinate plus
  constant are charged at the upper bound or split, not refused; no extents.
- *Keep:* one integer offset per dimension on the access itself. The pin's set
  of tuples per base access infers its arity from an arbitrary first element
  (`:555`, `:590`) and is DaCe-memlet-shaped; the paper's translation set per
  array is a projection we derive from the components, the output's included
  when the array is read and written. This is the solver's and the
  projections' stage (A4, A5), recorded here so that A3's access is not
  reshaped later.

**Versions and SSA dimensions.**

- *Replace.* `_get_SSA_dim` (`sdg.py:922-960`) takes the innermost scope's
  loops that a memlet does not index, from a set: under two hash seeds the
  same program yields `Dom = i*j*k + i*j` and `i*j*l + i*j` (executed), and
  `calculate_dominator_size` keeps only the first such dimension
  (`soap.py:636-643`). The same LU gives one data expression and streams along
  `k` as a single map and another that streams along `i` as nested maps
  (executed); an intermediate read by a later statement is charged the
  consumer's reduction axis, `ikl + il` for a truth of `il` (executed).
  `eq_accesses` calls two accesses equal when they share no variable at all
  (`utils.py:433-441`, executed), and versions are a traversal counter in a
  name suffix (`sdg.py:594-607`).
- *Keep two pieces:* the registration condition that an output which indexes
  every axis of its scope has no version axis (`sdg.py:752`, `:781`), as a
  check; and streaming along a reduction axis, for the schedule's stage (B1).
- *So:* a read of an array its statement writes names the update whose value
  it sees, as the version rule has it; the paper's version axis, its `{0, 1}`
  translation and its premise are derived from that and checked on the
  declaration, never inferred from loops. Example 1's reads name `t` while its
  write names `t+1`, the paper's property (7), and get no version axis.

**Not settled:** the pin's solver replies for these statements (a stub
answered); whether `sym_reduction` is ever unsound rather than weaker; and the
collapsed-map shapes the pin's own benchmarks use, which the probes did not
rebuild from source.

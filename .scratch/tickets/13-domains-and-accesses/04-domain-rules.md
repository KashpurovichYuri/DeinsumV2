# 04: Domain rules

**What to build:** Let each loop of a statement run between bounds that may depend on the
loops around it and on the extents, so a triangle, a trailing square, an uneven split and a
window are declared and not enumerated; and let points, work, an address's chain of versions
and the producer of a version be answered without visiting updates.

**Spec:** [13 — Declare general statements](../../specs/13-domains-and-accesses.md), the domain rule row and the decisions on work and chains.

**Reading first:** the pin's ranges and access offsets (`update_ranges`, `_get_SSA_dim`, `AccessParams` in the pin's `soap.py` and `sdg.py`), reviewed with `code-review`'s two axes against the paper's §3 before implementation, as the [plan directs](../../plans/soap-engine.md#reviewing-the-pin-before-an-interface-is-settled); its adopt, adapt or replace lines are cited in the decisions.

**Blocked by:** [03 — Components with offsets and several operands](03-components-and-operands.md).

**Status:** closed on 2026-12-28 at `cf1ddc2`, after a review on both axes of each round, a review of the fixes and one confirmation read. Round one `c99e2eb..112b146`, round two `112b146..356f9b2`, the fixes `3847924..67f36c2`, the tidy round `1023862` and `b3218e7`, the last corrections `cf1ddc2`; 529 tests in 184 seconds (below)

- [x] A domain rule gives each axis a lower and an upper bound, each an integer, an extent, an outer axis, or a sum of such terms with an integer constant; without a rule an axis runs from zero to its extent. A bound naming its own axis or an inner one is refused as not a loop nest, naming the axis. The spelling is this ticket's to settle and record.
- [x] Control, TRMM: `C[i,j] = Σ_{k≤i} A[i,k]·B[k,j]`; the chain of `C[i,j]` has `i+1` steps, `producer(word, step)` inverts it, and work is `|j|·N(N+1)/2`, all compared with plain loops at small extents.
- [x] Controls of the boundary: the triangular sum `s[i] = Σ_{j≤i} a[i,j]·b[j]`, work `N(N+1)/2`; the uneven split `j < i + w` with `w` an extent, work `Σᵢ min(i+w, N)`; an empty inner domain, `j < i − 2`, whose first addresses have a chain of no updates, keep version 0 and remain outputs at their input value, never stored (the first text said "stored", which the code contradicts; corrected on the confirmation read); and a window, the three-tap filter `O[i] = k₋₁·I[i−1] + k₀·I[i] + k₁·I[i+1]` for `0 < i < N − 1`, where the rule is what keeps every access inside `I` and the same accesses without it are refused.
- [x] The size of an access's image over the domain, exactly: for a rectangular access the extent per dimension, and for a ruled domain the count of distinct addresses read, as `N(N+1)/2` for the triangle `k < i` of a dense array, by a formula in the extents wherever the affine structure gives one and by enumeration where none is found, which is then said. The compulsory floor sums images, so a program reading a triangle of a dense array is not charged the whole array; compared with enumeration on the controls.
- [x] Nothing above visits an update to answer: `work_of`, `reduction_step` and `producer` return at extents of a thousand as fast as at four, and `points` yields lazily; a test shows it.
- [x] `analyze_io` on each control returns the compulsory floor and a reason naming the ruled domain for the capacity term.
- [x] Every existing test passes unchanged; the three module commands print the same numbers.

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

## Decisions taken on 2026-12-27 before implementation

Settled by the main agent under the spec's leave ("the spelling of the domain rule ... is its
ticket's to settle and record"), each checked by a prototype under `/tmp/opencode` against plain
loops before an implementer was briefed. The prototype is not kept; the package's tests are the
evidence that stays.

**Spelling.** A statement takes two keyword-only arguments beside the two forms it has,
`Statement(..., order=..., bounds=...)`. `order` is a string: a permutation of the statement's axes
that is its loop order; without it the loop order is today's, every axis in the extents' order with the
reduction axes in their places in their declared order. (Corrected on review: the first text of this
paragraph said the reduction ran innermost.) `bounds` maps an axis to a pair `(lower, upper)`,
half-open as the paper's Python ranges are, `lower <= x < upper`, cut to `0 <= x < extent`; an axis
without an entry runs from zero to its extent. A bound is an integer or a string: a sum of terms
joined by `+` or `-`, a term being a lowercase letter naming an axis outer to the bounded one in the
loop order, an uppercase letter naming the extent of that axis (which the program binds, whether or
not the axis is the statement's), or an integer. A coefficient, a space or another character is
refused, as is a bound naming its own axis or an inner one (*not a loop nest*, naming the axis and
the loop order), a letter that names neither an outer axis nor an extent, a key that is not an axis
of the statement, and an `order` that is not a permutation. Uppercase extents keep a window's
`I-1`, the extent of `i` on `i`'s own bound, distinct from the coordinate `i`, which the rule forbids
the bound to name. So TRMM is `Statement(Access("A", "ik"), Access("B", "kj"), Access("C", "ij"),
"k", bounds={"k": (0, "i+1")})`; LU's update, in 05, takes `order="kij"` with `i` and `j` from
`"k+1"`.

**The loop order is the statement's.** `program.axes[name]` is the declared order where one is
declared and today's order otherwise, and `loop_order(name)` likewise, so a declared order is the
one order the points, the rules and `Point.indices` share. A rule is read against the loop order:
"outer" is before it there. A declared order is what puts a reduction axis outermost, which LU's
and Cholesky's nests and Example 1's need for their bounds to be affine in the axes around them;
with the default order LU's rule would be `k < min(i, j)`, which the grammar cannot spell. The
chain of an address is its updates in the loop order restricted to the reduction axes.

**One summation counts everything.** A private module of the package, behind `Program` and tested
through it, counts the integer points of a ruled domain: axes with numeric extents, per axis a
conjunction of inclusive bounds `L <= x <= U`, each affine with unit coefficients in the earlier
axes and an integer constant, and conditions `g >= 0` affine over any axes. It sums from the
innermost axis outward, as the pin's `count_V` does (`soap.py:713-722`), by Faulhaber's polynomials
in exact rationals from the standard library; where the pin has no clip, a bound here is cut at the
extent, so at each level the range of the axis is `[max L, min U]`, and which bound is the greatest
lower or least upper one is a case split on the axes outside, ties broken by index so the cases are
disjoint; each case's non-emptiness is a condition carried outward. Every condition's sign is first
settled over the axes' bounding intervals; one that stays undecided is read as a bound on its
latest named axis, which a coefficient of one gives directly and a coefficient of another size
gives when the condition names that axis alone (by the ceiling or floor); a condition naming two
axes with a non-unit coefficient on the later one is refused, naming the two bounds, and the
declaration with it, which is the spec's "where an inverse cannot be given the declaration is
refused, and the refusal says so". Prototype: it agreed with plain loops on every accepted one of
33,000 random domains of one to five axes with adversarial signs and on the shapes below, refused
about one in a hundred of the random ones and none of the shapes, and ran in under two
milliseconds at extents of a thousand (twenty-eight on a pathological five-axis nest).
`work_of`, the chain of an address, the position of an update in it and its inverse, the points at
which an access selects an address and the size of an access's image are all counts of such a
domain: a chain is the statement's domain with the output's coordinates fixed, the position a
count with one reduction axis cut at the update's coordinate, the inverse a search on that count,
a fibre the domain with an access's axes fixed.

**An access's image is a projection, taken by elimination.** The image of an access over a ruled
domain is the projection of the domain onto the axes the access selects, in their loop order. The
selected axes' bounds become conditions; then each non-selected axis is eliminated from the
innermost outward: its feasible set is an interval (its bounds, the clip, and the conditions naming
it), non-empty exactly when each lower bound is at most each upper bound, and each of those
conditions is affine in the axes outside it and becomes a bound on its latest named axis. What
remains is a ruled domain on the selected axes, which the summation counts. Prototype: exact on
every accepted one of 37,756 random cases and on TRMM's three images, LU's three and Example 1's;
it refused five in a hundred of the random ones, by the same two-axis coefficient as above, and
none of the shapes; TRMM's `B[k,j]`, a million addresses at a thousand, in a tenth of a
millisecond. Where elimination is refused, the image is counted by enumeration: each address of
the access's bounding interval is kept if its fibre is non-empty, which the same elimination
decides with every selected coordinate a constant, where nothing can be refused. `image_size(name,
access)` returns the count and says which of the two gave it; the floor sums images, so a program
reading a triangle of a dense array is not charged the whole array. The union of several
accesses' images, which the floor's rule needs for an array read through several accesses or
updated in place, is counted by inclusion and exclusion over their intersections, an intersection
being the same elimination over one copy of the statement's domain per access with the selected
coordinates equated in array coordinates.

**Two rounds, each reviewed on both axes before the next.** Round one declares (rules, orders,
refusals, `points`, `words`), counts work in closed form, inverts the chains and moves the four
consumers of `reduction_lengths` to `chain_length(word)`, counts images by enumeration so the
floor is exact from the first round, and declares the controls with the report's reason. Round two
replaces enumeration by elimination where it is not refused, adds the intersections, and makes
the floor of a triangular declaration at a thousand a count of milliseconds. One confirmation
read closes the ticket.

**Consumers.** `reduction_lengths` was a count per statement, which a ruled chain cannot give: it
goes, and `chain_length(word)` answers per address, any length including none; replay's drop and
finish, the graph's consumers and the emitter's box orders ask it. A box order visits the steps of
each address's own chain, so it visits exactly the domain's points, and replay checks it as
before. `written(name)` keeps its meaning, the bounding ranges per dimension of the addresses a
statement writes; whether an address is written is `chain_length(word) > 0`. `update_with_most_words`
visits the grid's points that lie in the domain; its docstring says that a ruled domain may hold an
update outside the grid, so the count is a lower bound on the most any update needs there, and
replay's capacity check stays the authority. `_underived` gains "a ruled domain" as a feature, and
`soap_reference` records a ruled statement's work as the pin's `count_V` would spell it, a nested
sum over its loop triples, not the product of the loop symbols, and names the clip the pin lacks.

**Controls, declared in `kernels/controls.py`.** `trmm(m, n)`: `C[i,j] += A[i,k]·B[k,j]`, `k < i+1`,
`A` m by m, `B` and `C` m by n, work `n·m(m+1)/2`, floor `m(m+1)/2 + 2mn`. `triangular_sum(n)`:
`s[i] = Σ_{j<i+1} a[i,j]·b[j]`, work `N(N+1)/2`, floor `N(N+1)/2 + 2N`. `uneven_split(n, w)`:
`s[i] = Σ_{j<i+w} a[i,j]·b[j]`, work `Σᵢ min(i+w, N)`. `short_inner(n)`: `s[i] = Σ_{j<i-2}
a[i,j]·b[j]` in place, work `Σᵢ max(i-2, 0)`, whose first chains have no update. `three_tap_filter(n)`:
`O[i-1] = k₋₁·I[i-1] + k₀·I[i] + k₁·I[i+1]` for `0 < i < N-1`, `I` of `N` and `O` of `N-2` stated
with `shapes`, the taps scalar inputs; the same accesses over `i < N` are refused since `I[i-1]`
leaves `I` at `i = 0`. The names are the implementer's to improve and record.

## Round one, implemented and reviewed on 2026-12-27

Implemented in `8e41302..112b146`, seven commits: `c99e2eb` the rule and the order, `729d855`
the summation (`_domain_count.py`, with `_domain_rules.py`), `d34ccbf` the chains and the four
consumers, `005bb29` the images by enumeration and the exact floor, `df98bfd` the controls and the
report's reason, then two follow-ups, a chain count in integer arithmetic and a test's escape.
Two bodies were reworded after the review with an identical tree, so the range was reviewed at
`eb63e37` and reads as above. 495 tests in about 180 seconds; the three module commands
byte-identical to the base.

**Numbers, each equal to a plain-loop reference with values.** `trmm(4,3)`: work 30, floor 34,
reads 22, writes 12, peak 12. `triangular_sum(5)`: 15, 25, 20, 5, 6. `uneven_split(5,3)`: 22,
32, 27, 5, 7. `short_inner(6)`, in place: 6, 15, 12, 3, 4. `three_tap_filter(7)`: 5, 15, 10, 5, 7.
The short inner's floor is `(N-3)(N-2)/2 + 3(N-3)`: the image of `a` is the work, `b` is read at
`N-3` addresses and `s` is read at its first steps and stored at `N-3`. The brief gave
`(N-2)(N-1)/2 + (N-2) + 2(N-3)`, which does not follow from the rule; the implementer was right.

**Surface the code has and the spec's rows did not name.** `Program.chain_length(word)`, the
updates in an address's chain, any length including none, which replaces `reduction_lengths`;
`chain_axes(name)`, the loop order restricted to the reduction axes, since a declared order may
reorder a reduction; `in_domain(point)`; `image_size(name, access)`. `Statement.bounds` is kept
as a tuple of `(axis, (lower, upper))` pairs sorted by axis. `update_with_most_words` returns
`(None, ())` for an empty domain and, off the grid, stands the first update in loop order in, so
`_infeasible` can still find an update no capacity holds. `BoxOrder.blocks` refuses a cut
reduction on a ruled statement, naming the reason; no tile reaches it, since a ruled group has
none. Whether a two-axis comparison is refused depends on the extents: a condition undecided over
a large bounding box may be settled over a small one. A repeated term such as `i+i` is a sum, not
the coefficient `2i` the rule refuses, as the spec's row reads "a sum of such terms".

**Review, two axes, fresh reviewers.** *Spec:* every round-one requirement agreed with plain loops
on the reviewer's own probes, points on seven shapes and every traversal, work on 5,976 random
domains with none wrong, chains on 4,495, the floor against the rule on 777 random programs, every
box order on TRMM. Found: the pin's clip is named in docstrings only, so the uneven split's
recorded expression evaluates to fourteen beside our thirteen; the fresh-output check's cost is
stated in no record; `uses_per_word` keeps a stale entry for a tensor a ruled statement reads
(`trmm(3,2)` says three for `B` where `uses_of(B[2,0])` is one); a superscript digit is refused
by `int()` and not by name; an `if True:` and an unread local remain. New with this round and
given to ticket 07: `candidate()` raises `unfinished program` on an accepted program whose ruled
consumer leaves part of an intermediate unread, since a supplied box makes each word once before
its first reader. *Standards:* three repeated checks, a module's role misstated one commit after
it was written, a new public refusal in no docstring; as judgement calls, helpers in `model.py`
that reach only into the private rule representation, four duplicated shapes, ruled-or-rectangular
tested at seventeen sites in three spellings, names that mislead (`Rule.axes` holds the loop
order; `_chain` a string and `_chains` an integer; `_span` beside the glossary's span), dead code,
tests that re-declare the kernels they exercise and assert whole sentences where the house style
asserts the key phrase. Measured: rectangular construction 12.6 to 51.6 microseconds, O(axes);
ruled replay spends half its time in an uncached `_produce`, 203 microseconds an update against
26 for a GEMM; and `trmm(1000,1000)` constructs in 19.5 seconds and its floor takes 474, because
the fresh-output check and the floor enumerate every address, which `Program`'s docstring does
not say and the extent test sidesteps by its one shape that skips both.

**Disposition.** Round two takes the performance findings, which share one cause, enumeration
where elimination is due: images by elimination where it is not refused, the intersections, the
fresh-output check and the floor by `image_size`, a cached `_produce`, the clip in the record with
both counts, `uses_per_word`, the superscript digit, and the hygiene findings above, with the
docstrings disclosing what still enumerates. Ticket 07 takes the new raise. Ticket 06 re-scopes
its README and glossary work against what this round delivered and takes the glossary's stale
*Offset* entry and the operation table's new queries.

## Round two, implemented on 2026-12-28

`112b146..356f9b2`, five commits (their hashes as a rebase left them after it reworded three bodies, the tree identical): `2c2f0ec` the image by elimination (`_domain_image.py`),
`1c69f05` the unions and differences and the fresh-output check by image size, `3d6cb24` the pin's
clip in the record, `68368b5` the helpers gathered beside the rule, `356f9b2` the tests pruned and
their references shared. 514 tests in 193 seconds; the module commands byte-identical to the base;
no single test above a second and a half. `trmm(1000,1000)` constructs in 17 milliseconds and
states its floor in half a millisecond, from 19 seconds and 454; its three images in a quarter of a
millisecond at most. Replay of `trmm(40,40)` in statement order fell from 10.7 to 2.9 seconds
against 2.1 for a GEMM of the same work.

**The design as it landed, where it differs from the decisions above.** A system of copies is
spelled without equalities: its first axes are the array's own coordinates, one per tensor
dimension, cut to the shape; each copy of a statement's domain follows with only the axes its
access leaves free, and its bounds are written in the array's coordinates less the offsets. The
first spelling, one axis per copy and equalities between every pair, was built and exploded: a
four-copy intersection ran past 320 seconds because the summation's case splits multiplied over
the equalities. As a net, `count` takes a budget of cases, 5,000 per array, and a union is capped
at 255 terms; past either the array falls back to the address loop, which stays exact. The net was
checked by forcing budgets from none to sixty cases: up to 63 arrays fell back and every floor
stayed exact. `image_size` returns `ImageSize(addresses, formula)` and `enumerated_images` lists
the accesses the floor took by enumeration. The pin's clip is in the record twice: a field
`SoapReference.work_counts`, ours and the pin's where they differ and `None` where they agree, and
a sentence in the group's and the certificate's explanation, as in "Work of s: 13 with each bound
cut at the extent, 14 under the pinned count_V, which never clips."

**The brief's errors, corrected by the implementer.** A cached producer cannot speed a replay,
each step being produced once; the cost was the binary search, six or seven counts per step, and
`chain_box` now reads a step off by division where the inner chain axes' bounds name no chain
axis. A triangular SYRK-shaped declaration needs its output in place, a fresh one leaving the
upper triangle unwritten. `Rule.empty` has a caller, an empty copy that projects onto nothing.

**Left as recorded.** `reach` and `reaches` (the least and greatest coordinate of an axis) live in
`_domain_count.py`, since they need the summation and the rule module cannot import it back.
Ruled-or-rectangular is one spelling, `statement.bounds`, across the package's modules; the
private modules read their own `Rule.declared`. A ruled replay still costs about one and a half a
GEMM per update, in `sources` and the emitter's per-point touches.

## Review of round two, 2026-12-28: the Standards axis

Range `112b146..356f9b2`, a fresh read-only reviewer, every command under a timeout; 514 tests in
180 seconds. Of round one's eleven findings on this axis, seven are closed (the repeated checks,
the module's role, the box order's documented refusal, the helpers moved beside the rule, the
misleading names, the dead code, the glossary's *Offset* entry) and one is closed on its
measurement (the floor and the fresh-output check no longer enumerate; a ruled replay costs 1.42
times a GEMM of the same work; no new test above 1.25 seconds). Three are partly closed: the same
kind of duplication was reintroduced (the floor's rule in three spellings, the clip bound at four
sites, `_settled` and `_refusal` defined in two modules with different meanings); twenty sites
still test ruled-or-rectangular, though in one spelling; and the tests still spell a control's
statement inline at a dozen sites rather than through the shared declaration, so the last commit's
body overstates.

**Hard violations.** A repeated check: `RuledImageTests` still loops over programs another of its
tests covers across every control. **The case budget has no test**: instrumented over the suite's
ruled classes, `count` received a budget 1,838 times and refused none; the record's "every floor
stayed exact" was a probe, not a test; only the terms cap is tested. Three commit bodies state
what moved without why.

**Judgement calls.** The budget's two numbers say what they cap and not why. **The fallback is
invisible where it matters**: on a nine-access program the floor visited addresses, yet
`enumerated_images` was empty and every `ImageSize` read `formula=True`, because a bare
`ValueError` is caught and a spent budget, a refused projection and a programming error cannot be
told apart, and the floor's own fallback records nothing. Dead code: `Budget.spend` has no caller;
the `_produced` memo added for round one never hits (31,200 misses in one replay). Primitive
obsession: a positional bool in `ImageSize`, `chain_box`'s bare three-tuple, a system as a pair;
`_address_ranges`'s `shape` parameter cannot bind. `chain_box` borrows the glossary's *Box* for a
reduction axis's interval. In tests: a local `syrk` shadows the kernel, `w` for a boolean and
`first` for an access in `floor_by_rule`, a mutable default, and wall-clock assertions with six
times headroom. `analyze.py` calls a private method of the model, by an existing precedent.

**Decision on the budget, for the follow-up.** It was a net against the explosion of a formulation
that no longer exists, the copies spelled with equalities, which the array-coordinate spelling
replaced. The follow-up searches for an accepted declaration whose union of images needs more
cases than the budget: if one is found, a public test trips the budget and asserts the exact
fallback; if none is, the budget and `Budget` go as speculative and the terms cap, which is
tested, stays. Either way the fallback becomes observable: a refused projection and a spent budget
raise one private exception, distinct from a programming error, and `enumerated_images` names every
array the floor counted by visiting addresses.

## Review of round two, 2026-12-28: the Spec axis

Run again after the interruption, a fresh read-only reviewer under timeouts; 514 tests in 177
seconds; the module commands byte-identical. Every checkbox held under probe except where the three
defects below reach: 5,456 random image sizes by formula, 400 random floors equal to the rule
address by address with the statement order's traffic at least the floor, the terms cap tripping
on 42 of 200 random programs with an in-place writer and visiting addresses exactly, the floor
exact under eleven forced budgets.

**W1, chains wrong on an accepted declaration.** `chain_box`, the speed-up of `3d6cb24`, reads a
step off by division and refuses the box only where an inner chain axis's bound names a chain
axis; it ignores an output axis inner to a chain axis whose bound names it, which, fixed at the
output coordinate, cuts the chain axis's range. On `s[i] = Σ_{k>=i} a[k,i]·b[k]` with
`order="ki"` the steps of `s[1]` read `[1,2,3]` for `[0,1,2]`, `producer(s[1], 0)` lies outside
the domain, statement order's replay raises `invalid load`, and `fallback` and `candidate()` raise;
a band product likewise. In a census of 1,546 accepted random programs the base raises on none and
round two on some; one chain in 400 mis-steps. The published controls hide it. Against the row
"Statement order is legal for every accepted declaration: it is the canonical order".

**W2, a refused projection sized by the wrong array.** `image_size`'s fallback enumerates with the
statement's output shape rather than the access's array's, from `68368b5`: an operand of ten words
is reported as four, and a scalar output with a rank-one operand raises `IndexError`, 35 of 36,856
accepted random declarations.

**W3, the record's agreement where the pin disagrees.** `work_counts` compares our count with an
exact count of the unclipped domain, which counts an empty range as empty; the pin's `count_V`
evaluates Faulhaber's polynomials, which go negative there. Evaluated in SymPy as `soap.py:713-722`
does, the short inner domain's expression gives 3 against our 6 while `work_counts` says they
agree; Example 1 at `T = N = 8` would read 0 against our 12; the uneven split's 14 against 13 is
right. The pin lacks not only the clip but the empty range.

**Partial.** No test times `reduction_step` and `producer` at a thousand, which checkbox 5's "a
test shows it" asks. A fresh-output refusal walks the array's addresses in index order to the first
unwritten one, 24 seconds at a thousand; the accepted path is a count, and the `Program` row asks
the ticket to state each check's cost: **the accepted path is one count of the output's image, and
a refusal costs the walk to the first unwritten address, the array's size at worst.** Round one's
finding 6, a raise on an accepted declaration, is regressed by W1 and W2. The glossary's *Offset*
entry was rewritten here, which ticket 06's line still lists as its own.

**Disposition.** One follow-up round closes both axes' findings: the box's condition made complete
or the box withdrawn for the exact search, with the two shapes and a census as tests; the fallback
sized by its access's array; the pin's number evaluated as the pin does, by Faulhaber's polynomials
over the declared ranges, with the reason in the record; the fallback observable and the budget
tested or removed; the rest of the Standards list; the at-a-thousand tests for the chain. Then
three commit bodies reworded on the clean tree, a review of the fixes on both axes, and one
confirmation read.

## Follow-up round, implemented on 2026-12-28

`3847924..67f36c2`, five commits: `1fccfde` the chain's step exact on every declaration, `08356c8`
the refused image sized by its own array, `71bc8a4` the pinned work evaluated as the pin does,
`9127cde` where images are counted by visiting made visible, `67f36c2` the floor's rule in one
shape. 528 tests in about 190 seconds; the module commands byte-identical to the base; no edit in
the tree that the implementer did not make.

**The chain's step.** The brief offered a syntactic condition or the search; the syntactic one was
built first and left an LU-shaped nest at seven times a GEMM's cost per update, since each search
count on such a nest runs the whole case split. What landed is semantic and complete by
construction: the chain's per-axis ranges are taken once per address by the elimination the images
use, and the chain is read as digits exactly when its count equals the product of their sizes; any
other chain is searched. TRMM and LU's nest both read as digits; `trmm(40,40)` replays in 2.6
seconds and the trailing square in 3.0, against 2.8 and 2.6 before the fix, the second with wrong
steps. **The census**, the reviewer's own probe: 1,546 accepted random programs and 34,012
operations raise nowhere beyond the probe's deliberate producer on unwritten addresses, where round
two raised on a statement-order replay, a fallback and four image sizes.

**The case budget is gone.** Three random families, about 4,800 accepted programs, up to eight
groups of accesses with every axis ruled by its outer axes: the most any union needed was 601
cases against the budget of 5,000, almost all under a hundred. The terms cap stays with its test,
and its comment says why: nine groups cost the count ten to forty times the address loop. A
refused projection, a spent cap and a programming error are now distinct: `NoFormula` is raised by
name, `enumerated_images` lists every array whose floor was counted by visiting addresses, and an
access's `ImageSize.formula` is false when its image was. `Program`'s docstring states the
fresh-output check's cost as the spec's row asks.

**The pin's number** is the nested evaluation of Faulhaber's sums over the declared ranges, one
case, no clip, an empty range worth what the polynomial says; it matched SymPy's `Sum(...).doit()`
nested as the pin does on six named shapes and 300 random rules. `work_counts`: `short_inner(6)`
`(6, 3)`, Example 1 at `T = N = 8` `(12, 0)`, `uneven_split(4,2)` `(13, 14)`, `trmm(4,3)` `None`.

**Tests.** The two shapes the reviewer found, an address breaking an output axis's own bounds, 302
non-empty random chains over about 1,100 programs with both paths counted, a census of 200 random
programs replayed in statement order, and the two at-a-thousand tests of the chain's step. The
floor's rule is one `FirstReads`, built once and read by the boxes, the counted unions and the
address loop; the clip is one function; the helpers that two modules had defined under one name
with two meanings bear names that say which; 26 inline spellings of the controls in the tests use
`tests/declarations.py`.

**Left as recorded.** The three-tap window statement is still spelled twice in the tests, the two
differing by their function, and a Cholesky-shaped nest once. Three commit bodies the Standards
review named are reworded by the rebase above.

## Review of the fixes, 2026-12-28, and the tidy round

`3847924..67f36c2` reviewed on both axes by fresh reviewers under timeouts; 528 tests. *Spec:*
W1, W2 and W3 closed, each reproduced on the tree before the fixes and gone after: the two shapes
replay with values against plain loops and the report answers; a census of 1,000 further random
programs and 35,100 operations raises nowhere the earlier tree did not; 510 chains on 654 nests
equal plain loops on both paths of the step, the search path agreeing when the digit path is forced
off; SymPy's evaluation of 281 ruled records agrees with the pin's number; 480 unions of images stay
exact, none above 227 milliseconds. *Standards:* no hard violation in the five commits; every
round-two finding closed but two left open by omission, the copies system a bare pair and the
analysis calling a private method of the model by an existing precedent. One new defect: the
fallback was disclosed only for an array the statement itself writes, `image_size` reading the visit
record under the statement's name. Two notes for other tickets: a statement reading its own in-place
array through another access raises on statement order and on the report, 116 of the reviewer's
1,000 programs, which is ticket 05's line and ticket 07's; and the step's search path costs
logarithmically in the extent, 2.3 milliseconds at a thousand against a hundredth on the digit
path, now a sentence in `producer`'s docstring, the at-a-thousand tests covering the digit path.

**The tidy round**, the two commits `1023862` and `b3218e7`: `1023862` the visit said on the access's array, with a test
on an input read through nine shifts that fails on the package before it; `b3218e7` the dead local,
the shadowing names, the shapes declared once, the names the reviews listed. 529 tests in 181
seconds; the module commands byte-identical. One commit body that cited counts is reworded by the
rebase that left these hashes.

## Confirmation read and closure, 2026-12-28

A fresh read-only reader against the final tree, every command under a timeout. **All seven
checkboxes confirmed by probe**: 25 refusals each naming its rule and the repeated terms accepted;
TRMM at four sizes against plain loops; the boundary controls; the image of every access of every
control equal to enumeration, TRMM's triangle by formula, a refused projection by enumeration and
listed, `trmm(1000,1)` charged for what it reads; fifty answers of the chain's queries at four and
at a thousand; the report on each control; the suite and the module commands against the base.
**The record true**: the five controls' numbers, `trmm(1000,1000)` in 17 milliseconds and half a
millisecond, `work_counts`, the nine-shift visit said, the search path's logarithmic cost, the
refusal's walk, and a census of the reader's own, 1,700 accepted random programs and 45,623
operations, with no raise outside the two recorded classes that are tickets 05's and 07's, and
every count equal to plain loops. **The spec's rows true** of the code, with one refusal the row
lists and this tree does not raise, a same-statement read whose producer follows it, which is
ticket 05's row; and one testing clause ahead of the tests, random declarations asked to answer
from the report, which rests on the reviewers' and the reader's probes until ticket 07's census
program.

**What it left, and its disposition.** The README said the short inner's unwritten addresses were
"still stored as output"; they are outputs at their input value and never stored, as the code, the
spec's decision and the kernel's docstring say: corrected in `cf1ddc2`, with the same word in this
ticket's third checkbox, in ticket 05's line on an output with offsets, and in the spec's testing
decision. The comment on the terms cap understated a measured ratio; it now gives it as measured on
one shape, seventy-odd times by the reader and sixty-odd by the implementer, the terms doubling
with each group. One test asserted a whole sentence; it asserts its phrases. Five record commits
had subjects over fifty characters, mine, and one code body cited counts: reworded by the rebase
that follows this record. Noticed and not this ticket's: at a capacity no trace fits, the report's
lower bound is its strongest phase count, above the floor, as the base answers too, for ticket 07
to judge; and a sibling test still asserts the whole work sentence, for ticket 07's list.

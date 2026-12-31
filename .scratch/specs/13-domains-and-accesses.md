# 13 · Declare general statements: domains, offsets, several operands, in-place versions

**Status:** approved on 2026-12-26, after the user's questions on validation, the Table 2
rows and the interface; from the [engine plan](../plans/soap-engine.md)'s A3 and the
[SOAP restatement](../../papers/notes/soap-restatement.md)'s §4, §5.7 and §8.1. It takes the
roadmap's [stage 13](../plans/09-20.md#13--domains-and-accesses), whose criteria it keeps, and
comes before the solver (A4) and the projections (A5). Tickets 01, 02 and 03 closed on
2026-12-27, 04 on 2026-12-28 and 05 and 07 on 2026-12-29, each after a review on both axes and confirmation reads; 06 remains.
[Roadmap](../plans/09-20.md) · [reading of the pin's statement model](../tickets/09-analysis-and-ri/09-dace-decisions.md).

**Tickets:** [01 — Declare the chain controls](../tickets/13-domains-and-accesses/01-declare-the-chain-controls.md) ·
[02 — Sources as versions and the update in place](../tickets/13-domains-and-accesses/02-sources-as-versions.md) ·
[03 — Components with offsets and several operands](../tickets/13-domains-and-accesses/03-components-and-operands.md) ·
[04 — Domain rules](../tickets/13-domains-and-accesses/04-domain-rules.md) ·
[05 — Same-statement reads](../tickets/13-domains-and-accesses/05-same-statement-reads.md) ·
[06 — Declare every Table 2 row and document](../tickets/13-domains-and-accesses/06-declare-the-rows-and-document.md) ·
[07 — The report answers on every accepted declaration](../tickets/13-domains-and-accesses/07-report-answers-on-every-declaration.md).

## Problem statement

A declaration today is a product of extents, a binary multiply–accumulate with one access per
operand and no offsets, a result that starts at zero and belongs to one statement, and reads of
the completed elements of *earlier* statements only. SOAP's definition (§3, properties 1–8) and
the rows of its Table 2 have none of those restrictions: TRMM reduces over `k ≤ i`, LU and
Cholesky update a triangle or a trailing square in place and read elements their own statement
completed, SYMM reads four operands, the paper's first example is a stencil with four offset
accesses to two arrays, and a filter reads its input at translated positions. For such a program the
engine can state nothing today, and it cannot say where the pin's or the paper's assumptions
differ from its own.

The restatement settles what a declaration must carry (§8.1): a domain rule per axis, an extent
or a bound in the outer variables; shapes stated once; a list of components per array, each a
coordinate selection plus an integer offset; a list of operands with a function the I/O analysis
never inspects; which version of an array a read names; the reduction order, kept; a work count
for a non-rectangular domain; and the update's words over all components.

## Solution and user stories

`Program` stays the one declaration and keeps every query it answers today. It accepts a general
statement form beside the binary `Statement`, which is unchanged. Everything downstream reads the
same queries, so `replay`, the statement-order schedule, the symbolic graph and `analyze_io` work
on a general declaration without new interfaces. One rule, **versions**, ties them together and
is the same rule for a GEMM, a stencil and LU (see Implementation decisions).

1. As a researcher, I declare LU in place, a time-stepping stencil, a filter with fixed taps or SYMM through
   the same `Program` as a GEMM, and I write no new schedule format, graph or replay to use them.
2. As a researcher, I state each loop's domain as a rule, an extent or a bound in the loops around
   it, so a triangle (`k ≤ i`), a trailing square (`i, j > k`) or a window (`0 < i < N − 1`) is
   declared, not enumerated.
3. As a researcher, I offset an access by constants (`A[i−1,t]`, `I[i+a,j+b]`) and give a
   statement any number of operands with the function it applies, where units and order matter to
   the arithmetic and never to the I/O analysis.
4. As a researcher, I declare an update in place by writing an array that is a program input, so
   its first step reads the address's current value at the cost of one read; an assignment by not
   listing the address among the operands, as a stencil overwrites its input array; and a statement
   that reads values its own earlier updates produced, as a stencil or LU does.
5. As a reader, I ask any declaration for its points in loop order, each point's addresses, the
   update whose value each read sees, its position in its address's chain of versions, its work
   and its update with the most words, and get the same kind of answer for the general form as for a GEMM.
6. As a schedule author, I take the statement-order schedule of a general declaration and replay
   it, with and without values; replay checks each access's version and the capacity exactly as
   for a GEMM, and a trace that runs an update before the update whose value it reads, or that
   overwrites a value a later reader still needs, is refused at that access.
7. As a researcher, I ask `analyze_io` for a general declaration and get its compulsory traffic,
   always a bound, and a reason naming the first feature whose capacity term is not derived yet:
   never an exception, never a number nothing certifies.
8. As a reviewer, I can refuse a declaration that is not a loop nest, whose access leaves its
   array, whose same-statement read has a first reader before its address's first update in the
   declared loop order, or whose offsets or bounds are not what the rules allow, or that reduces
   without reading its own output, and the refusal names its rule.
9. As a reviewer, I can check every count, address and source of a small general declaration
   against plain loops written from the paper's own nest, including a diagonal, an empty domain
   and an uneven split.
10. As a comparer with the paper, I ultimately find every row of Table 2 under `kernels/`,
    with the term and derivation stage. The selected rows below have declarations; the
    [complete census](../../papers/notes/soap-table2.md#table-2-targets) records the remaining rows.
11. As a comparer with the pin, I see in the declaration's data what the pin's statement graph
    would need, an access map with offsets per array and a range per scope, and where it stops,
    as the reading of its rules records.
12. As a user of the published declarations, `gemm`, `fusion` and `mttkrp` build the same programs
    as before, and every existing count, schedule and replayed cost is unchanged.

## Public interface

| Operation or result | Contract |
|---|---|
| `Access(name, axes, offsets=())` | A component of an access function vector: the coordinate selection it is today plus one integer offset per tensor dimension, added to the selected coordinate. No offsets, the default, means zero on every dimension and is spelled as zeros once the access exists. An offset that is not integral or not one per dimension is refused at construction, naming the rule. |
| `Statement(left, right, output, reduction)` | Unchanged: `output += left · right` over a rectangular domain, reduced in `reduction`'s order. It is the two-operand case of the general form, what a general statement with two operands and no function declares. It takes no `function`: a function is declared with `output=` and `operands=`. [One type, decided with the user on 2026-12-26.] |
| `Statement(output=…, operands=…, reduction=…, …)`, by keywords *[spelling settled by ticket 03]* | The general form of the same type: one output access, one or more operand components in order, the reduction axes in order; an optional pure `function(*operands)` that numerical replay applies and the I/O analysis never inspects; a loop order (`order=`) and a domain rule per axis (`bounds=`), defaulting to today's rectangular domain. Without a function the statement is the n-ary multiply–accumulate, `previous + ∏ operands`, the positional form's arithmetic, and it does not list its output: two operands and no function declare exactly what the positional form does, listing the output is how a statement with a function declares that it reads its own version, and a statement without a function that lists it is refused. There is no third call form: `left=` and `right=` beside `operands=` are not accepted, and `dataclasses.replace` spells a replaced operand through `operands=`. With a function the statement assigns, replacing the address's version, unless the output's address is among the operands, as the paper's property (7) has it: then each step reads the version at its canonical position, the previous step's value or, at the first, the free zero of a fresh array or the input value of one updated in place. A reduction that neither accumulates nor lists its output is refused, since every step but the last would be overwritten. [Decided with the user on 2026-12-26 in place of a `start` keyword.] |
| domain rule, `Statement(..., order=..., bounds=...)` *[spelling settled by ticket 04]* | `bounds` maps an axis to `(lower, upper)`, half-open and cut to `0 <= x < extent`; an axis without an entry runs from zero to its extent. Each bound is an integer or a string, a sum of terms joined by `+` or `-`: a lowercase letter naming an axis outer to the bounded one in the loop order, an uppercase letter naming the extent of an axis the program binds, or an integer; a repeated term is a sum, not a coefficient, which with whitespace or another character is refused. A bound naming its own axis or an inner one is refused as not a loop nest, naming the axis and the loop order. `order` is a permutation of the statement's axes, its loop order, which `program.axes[name]` and `loop_order(name)` follow; without it both keep today's order, every axis in the extents' order with the reduction axes in their places in their declared order. [Decided on 2026-12-27; the loop order is what lets a reduction axis run outermost, as LU's, Cholesky's and Example 1's nests need.] |
| `Program(extents, statements, outputs, in_place=(), shapes={})` | Accepts either form and binds extents as today; `shapes` states the shape of an array some access offsets, one positive extent per dimension, which every access of the array must fit. `outputs` stays explicit: it is where the program says which results are final, and it validates them. An array no statement writes is a program input, and `in_place` refuses to name one, every unwritten array being an input already; an array a statement writes is one only when `in_place` names it, and is then updated in place: without that word nothing would separate an in-place rank-1 update from a fresh product, since both are one statement whose output is the program's only output. Unknown, repeated and unwritten names are refused. [Decided with the user on 2026-12-26; the keyword's spelling was settled on the first implementation's review.] It refuses a bound outside the rule above, a bound naming its own or an inner axis, a rule the summation cannot order (a comparison of two axes with a coefficient other than one on the later one), an access that leaves its array at any point of the domain, a fresh array with an address no update writes, an array that two statements write, and a same-statement read whose first reader precedes its address's first update [Ticket 05 raises it under Rule A, settled with the user on 2026-12-29: a read of the array its statement writes, through another access than its listed output, is refused exactly when some address's first reader through that access precedes its first producer in the declared loop order, the read seeing the input where the statement writes the address later, while a read selecting the address its own update writes over a chain that continues is accepted, as an accumulator's first step is]. Each check is decided on the declaration's affine structure or its bounds, never by visiting updates; the ticket states each check's cost. [Ticket 04 states them: the rules and the nest on the affine structure; an access by each axis's exact range over the domain, a search on the count; a fresh output by one count of its image, a refusal walking the array's addresses in index order to the first unwritten one, the array's size at worst; the summation is evaluated at construction at a cost independent of the extents. Ticket 05 states the same-statement read's: by counts on the affine structure after the address's first update, never by visiting an update, 1 to 2 ms on the controls at extents of four and of a thousand, and a refusal naming the read and the bounds where the check cannot order them.] [Ticket 07: a declaration no array of which is an input, every array being written inside the program from the free zero, is accepted; every final output is then fresh and written whole, an output in place being an input, and the report's floor counts the stores of the final outputs alone, no array being read.] |
| `program.points`, `program.words`, `program.sources`, `program.producer`, `program.reduction_step`, `program.chain_length`, `program.chain_axes`, `program.in_domain`, `program.image_size`, `program.enumerated_images`, `program.updates_in_place`, `program.same_statement_reads`, `program.uses_of`, `program.readers_of`, `program.precedes`, `program.written` | Points in the loop order over the ruled domain; addresses with offsets; `sources(point)`, one source per read in operand order, each the update whose value the read sees, a `Point` of this or an earlier statement, or a `Word` of a program input when the version is the address's first, or the free zero where no update produced the version and the array is not an input, followed, only where the accumulator's read is implicit, by the accumulator's source; the position of an update in its address's chain of versions, any length including none; `chain_length(word)`, that length, which `reduction_lengths` gave per statement before a ruled chain could vary by address; `chain_axes(name)`, the loop order restricted to the reduction axes; `in_domain(point)`; `image_size(name, access)`, the addresses an access selects over its statement's domain as `ImageSize(addresses, formula)`, exact, by a count where the structure gives one and by enumeration where it is refused, over its cap on terms, or where a writer that assigns reads, through the access, the address it writes, and `enumerated_images`, the accesses whose image the floor counted by visiting addresses; the update producing an address at a position; whether the statement writing an array updates it in place; `same_statement_reads(name)`, the accesses of a statement that read the array it writes through another access than its listed output, in declared order, the feature the report names; `uses_of(word)`, the prescribed operand slots that read an address over every statement's points, exactly, counted per dimension from the one axis value whose coordinate plus offset is the index; `readers_of(word)`, the same per reading statement in declaration order; `precedes(first, second)`, whether one statement is declared before another, which with `readers_of` gives the readers an update in place waits for; and `written(name)`, the indices a statement's output writes per dimension. [The per-address queries replaced a count per tensor and a count per reader on the review of ticket 03, which found a volume divided by a size giving zero with offsets.] |
| `program.work_of`, `program.update_with_most_words`, `program.compulsory`, `program.total_words`, `program.incidence`, `program.address_groups` | Work is the number of points of the ruled domain, counted without visiting updates; the update with the most words is over all components (renamed from `widest_update` in ticket 03, decided with the user on 2026-12-26); the compulsory floor counts the addresses read at version 0 and the addresses of final outputs an update writes, by the rule below; incidence has a row per component. |
| `trace_in_statement_order(program)`, `replay(program, inputs, capacity, trace, recomputation=…)` | Renamed from `schedule_in_statement_order` (decided with the user on 2026-12-26): it returns a trace, which is a schedule only where replay accepts it; the old name stays an alias until the milestone's review, and its release flag gets a plainer spelling. Statement order is legal for every accepted declaration: it is the canonical order. Replay applies the version rule below, checks the rule and the capacity as today, and computes outputs with the declared function in exact arithmetic. |
| `analyze_io(program, capacity, recomputation, solver)` | For a general statement: the compulsory floor, with a reason naming the first feature whose capacity term is not derived (offsets, several operands, one operand, a ruled domain, an update in place or a same-statement dependence), and no count and no tile; the candidate family still offers the statement orders it offers a rectangular declaration, and no box to a statement with same-statement reads, since a box cannot be shown to hold every read's producer, and replay checks each. Never an exception and never a term without a certificate. [Ticket 07, 2026-12-29: the report answers on every accepted declaration. Where an update's distinct words exceed the capacity, no legal trace exists and the report claims the compulsory floor from construction, `certificate.no_trace` naming that update. Where every order of the candidate family misses, known once `candidate()` has counted every strategy, it claims the floor and names the miss of least peak, which proves nothing of a trace outside the family; until then `certificate` and `lower_bound` are `bounds`, the counts' certificate, which never moves and may stand above the floor, so the number may fall after the counting: the claim decided with the user, its laziness the main agent's decision under the user's standing instruction, awaiting the user's confirmation.] |
| `symbolic_graph(program)` | One edge per component with its offsets; a statement that reads its own output array gets a self-edge per reading component. |

The spelling of the domain rule and of the general statement is its ticket's to settle and
record; the contract above is what it must express.

## Implementation decisions

- **Versions are the rule.** The canonical order of a program is statement order, each statement
  in its declared loop order. Each address has a version 0, its input value if its array is a
  program input and otherwise the free zero, and one more for each update that writes it, in
  canonical order. Each read names the version at its own canonical position, and `sources`
  returns the update that produced it. A trace is legal when every access sees that version and
  no update overwrites a version while a reader of it in canonical order is still to run;
  recomputation under a rule makes an update again without changing its version, as today. This
  is the rule replay applies now, stated once: an accumulator's versions are its steps, an
  intermediate's readers see its last version, a stencil's and LU's reads see earlier updates of
  the same statement, and an update in place reads version 0, the array's input value, at its
  first step. A statement reads the address it writes exactly when that address is among the
  operands it reads, so no keyword is needed: the positional form always does, and the general
  form assigns unless the output's address is listed.
- **A multi-statement program changes the canonical order, nothing else.** Statements that must
  interleave, LU's division between two steps of its update, share a loop; a declared joint order
  (statements inside a shared outer loop, in statement order per iteration) makes `sources` name
  an update of another statement at a version that is not its last. That is the multi-statement
  generalization (A6, A7, the paper's subgraph statement) and is out of scope here; this
  milestone keeps versions, sources, legality and counting so that it adds only the order.
- **One declaration, deeper.** No new module or interface for consumers: the general form lives
  behind the queries `Program` already answers, and each consumer reads the declaration through
  them. A consumer that still reads `left` and `right` directly keeps doing so for the binary
  form and refuses the general one with a reason until its own milestone moves it to the queries.
- **The class proved for is stated in the declaration.** Accesses are coordinate selections plus
  integer offsets after one fixed permutation of coordinates, the class the paper's proofs cover
  (restatement §4.2); a non-injective or general affine access cannot be
  written in it and belongs to A5's §5.3 rule.
- **Two conventions the paper leaves open are decided here.** An access translated outside its
  array does not name a vertex: the declaration is refused, where the paper counts it
  (restatement §5.6). A fresh result's version 0 is the free zero, without a read; an
  array that is a program input has its input value there, read once by the first update that
  needs it; where a statement writes that array, `Program`'s `in_place` is what says so. The paper's CDAG gives every first version an input vertex, which the restatement
  shows to be the same budget (§1, change 1).
- **The compulsory floor counts addresses.** It is the least traffic any trace must pay: the addresses read
  from slow memory at version 0 and the addresses of final outputs that an update writes. An input no
  statement writes is charged the union of the images of all reads of it. An array updated in place is
  charged an address exactly when some read of it happens while it is still at version 0: a read by a
  statement declared before the address's first writer, the first step of a writer that accumulates, or
  any read of an address no update writes, which stays at version 0; a statement that assigns overwrites
  without reading, and a later reader of a written address sees a later version and is charged nothing.
  A statement reading its own array through another access is charged by the version it finds: an address no update of the statement writes, and the address the reader's own update writes where no earlier update of it precedes the reader, are at version 0 and charged; a writer that accumulates is charged that address by its first step, through its listed output, and one that assigns reads it through the other access, where that access selects the address it writes at some point the array's addresses are visited, which `enumerated_images` records; a closed form for the union of that charge with the other images is not derived, the visit being exact. [Ticket 05, correcting 04: `A[i,j] = A[j,i] + 1` over `j ≤ i` in place was charged 16 where the statement order replays 20.] An output updated in place stores only the addresses an update writes; a fresh output has
  every address written, which the declaration enforces. Intermediates are charged nothing. An access's
  image over a rectangular domain is a box, and sizes of combinations of boxes are exact by cutting each
  dimension at the interval endpoints; a ruled domain's image is a projection, counted by eliminating the axes the access leaves free, or by enumeration where that is refused or over its cap on terms, which `image_size` and `enumerated_images` say. [Ticket 04.] [Fixed on 2026-12-27 after
  a confirmation read of ticket 03 found a claimed floor above a replayed traffic: the floor had charged
  a read and a store for every word.]
- **A same-statement read's first producer precedes its first reader.** A read of the array its statement
  writes, through another access than its listed output, is refused exactly when some address's first
  reader through that access precedes its first producer in the declared loop order: the read would
  see the input where the statement writes the address, later. Every other such read names the last
  update of its address before the reader, and a read selecting the address its own update writes over
  a chain that continues is accepted, as an accumulator's first step is. The count is taken on the
  affine structure, never by visiting an update; where the check cannot order the bounds the
  declaration is refused, naming the read and the bounds. [Decided with the user on 2026-12-29 as
  Rule A, after the review of ticket 05 found the first form, the difference of the two updates'
  coordinates at the first output axis where they differ, accepting a forward read on an outer
  reduction axis and refusing legal nests with a false message.]
- **The loop order is the statement's own.** Axes in the declared order, spelled `order=` in ticket
  04; today's order stays the default, every axis in the program's extent order with the reduction
  axes in their places in their declared order, and `program.axes[name]` follows whichever holds.
  Reductions keep their
  order under the ordered contract; the restatement finds SOAP's class does the same (§2.3), and
  the (J,K)-tiled MTTKRP order is an order of a differently declared nest.
- **Work and chains without visiting updates.** Work sums the innermost extent over the outer
  coordinates; a version's position follows from the affine bounds; where an inverse cannot be
  given the declaration is refused, and the refusal says so. [Ticket 04: one summation, nested
  Faulhaber sums with case splits in exact rationals, counts the work, a chain, a fibre and an image
  at a cost independent of the extents; what is refused is a comparison of two axes with a
  coefficient other than one on the later one, at construction, naming the bounds. A chain's step
  is read by division where the chain is a product of its axes' ranges and searched otherwise, the
  search logarithmic in the extent.]
- **The pin's statement model is replaced, with its record kept.** Its merged ranges and largest
  member's work, its loop-derived SSA dimension and its `free_parameter` return are documented in
  [09/09](../tickets/09-analysis-and-ri/09-dace-decisions.md) and not reproduced.

## The controls: SOAP's Table 2

Every row is declared once under `kernels/` with the paper's own nest. This milestone makes each
declaration right, by the checks below, and has `analyze_io` answer its compulsory floor and name
the feature it lacks; the terms are the acceptance of the solver (A4) and the projections (A5),
each with a schedule that attains it up to the stated constant or a stated gap, which is
achievement 5 of the plan. The gaps are the restatement's (§5.6, §5.7).

| Row | Statement | Needs from this milestone | Paper's leading term | Gap on record |
|---|---|---|---|---|
| gemm | [`gemm`](../../src/deinsum/kernels/gemm.py) declares `C[i,j] += A[i,k]·B[k,j]` | nothing; the control | `2N²/√S` as printed; `2N³/√S` derived | source scaling omitted |
| 2mm | [`two_mm`](../../src/deinsum/kernels/controls.py) declares two GEMMs in a chain, `ij,jk->ik` then `ik,kl->il` | nothing; chains | `4N³/√S` | joint-cap derivation A8; summing isolated bounds is not justified |
| 3mm | [`polybench_three_mm`](../../src/deinsum/kernels/controls.py) declares `ij,jk->ik`, `kl,lm->km`, `ik,km->im`; `three_mm` retains the separate left chain | fresh outputs | `6N³/√S` | joint accounting, A8 |
| syrk | [`syrk`](../../src/deinsum/kernels/controls.py) declares `C[i,j] += A[i,k]·A[j,k]`, the full square with `A` read through two accesses; PolyBench's kernel is triangular, `j ≤ i`, of work `MN(N+1)/2`, and is declared with 04's ruled domain | nothing; the triangular form needs a ruled domain | `MN²/√S` | the square yields the printed leading term through the union charge on `A`, not a proof for the triangle; the paper states no statement for the row |
| symm | the dense symmetric product, `C[i,j] = Σₖ A[i,k]·B[k,j]` with `A` square and symmetric: the same `M²N` multiply–accumulates as PolyBench's kernel, which reads only the lower triangle through two products over triangles | nothing beyond GEMM's; reading only the triangle is stage 14's symmetry | `2M²N/√S` | the kernel's two triangular statements scale `C` by `β` and write it twice; that form waits for several statements writing one array. `C += A·B + B·A`, the control of several operands declared in 03 and renamed `symmetrized_product`, is another statement, of work `2N³` and of the order of two GEMMs' traffic: the solver stage derives its own term, and it is compared with no row |
| trmm | `C[i,j] += A[i,k]·B[k,j]`, `k ≤ i` | a ruled domain on a reduction | `M²N/√S` | fresh-output transformation; source in-place proof open |
| lu | `A[i,j] -= A[i,k]·A[k,j]`, `i, j > k`, in place | a ruled domain, an update in place, same-statement reads | `2N³/(3√S)` | the paper's §5.1 split and §5.2 version (A5) |
| cholesky | `A[i,j] -= A[i,k]·A[j,k]`, `k < j < i`, in place; right-looking is a separate control | as LU | `N³/(3√S)` | as LU |
| stencil, Example 1 | `A[i,t+1] = (A[i−1,t]+A[i,t]+A[i+1,t])/3 + B[i]`, `t ≥ 1`, `t ≤ i < N−t` | offsets, operands, the function, a ruled domain, same-statement reads | none: Example 1 is the paper's §3 example and no row of its Table 2, whose stencil rows are PolyBench's jacobi, seidel, heat, fdtd, adi and deriche, the solver's targets | no leading term stated for it; our restatement's note on a fixed-boundary form is a lower-order matter beside Table 2's leading terms, which the extent caps the pin already applies settle in practice (A4) |
| fixed-tap filter | `O[i] = k₋₁·I[i−1] + k₀·I[i] + k₁·I[i+1]`, the taps scalar inputs | offsets, several operands, the function; over its valid outputs, a ruled domain | the paper states no row for it | Example 6's direct convolution reads its kernel as a tensor, `I[i+a,…]` with `a` a loop variable: a linear access, not a coordinate selection plus a constant, which this milestone refuses and the §5.3 rule handles (A5). Its `ρ_min = √S/2` follows from that example's case (1); `ρ_max = S/2` does not follow from the paper's stated bound, which gives `4S/9` |

**Table 2 as the paper prints it (p. 10).** Leading-order terms for thirty PolyBench kernels, analyzed as multi-statement SOAP, with the paper's improvement over the prior state of the art: adi `12N²T/√S`, atax `MN`, bicg `MN`, cholesky `N³/(3√S)` (2), correlation and covariance `M²N/√S` (2), deriche `3HW`, doitgen `2NP²·NQ·NR/√S`, durbin `3N²/2`, fdtd2d `2√3·NX·NY·T/√S`, floyd-warshall `2N³/√S` (2), gemm `2N²/√S` (as printed; cubic in the fixture and derivation), gemver `N²`, gesummv `2N²`, gramschmidt `MN²/√S`, heat3d `6N³T/∛S`, jacobi1d `2NT/S`, jacobi2d `4N²T/√S`, 2mm `4N³/√S`, 3mm `6N³/√S`, lu and ludcmp `2N³/(3√S)`, mvt `N²`, nussinov `N³/(3√S)`, seidel2d `4N²T/√S`, symm `2M²N/√S`, syr2k `2MN²/√S` (2), syrk `MN²/√S` (2), trisolv `N²/2`, trmm `M²N/√S`; then neural networks and other programs. Read from the paper on 2026-12-28: Example 1 and the fixed-tap filter are controls of the statement model and not rows; the stencil rows are PolyBench's stencils, the solver's targets.

Every row is PolyBench's kernel of that name, and is to be stated from its published nest,
read from PolyBench's source and not inferred from the paper's term: the paper names the
kernels and gives terms, not statements, and on 2026-12-27 the symm row was found to describe
another statement than the control declared for it. Where a kernel is not one SOAP statement,
as symm's two accumulations per iteration or LU's and Cholesky's divisions are not, the split
into statements is a decision recorded with the declaration.

Each row is declared by its **leading-order statement**, as the paper gives leading-order
terms, and says which of the kernel's statements it omits and why: the scaling of the output by
`β`, where PolyBench has it (GEMM, 2MM, SYRK, SYMM), and the divisions of LU and Cholesky, all
of compulsory-traffic order. Every number published for a control is the leading-order
program's: without the scaling the output is not read, and the compulsory floor is lower by its
size. The omitted statements return when several statements writing one array in statement order
is available, after the grouping engine, and each row then gains them. The compulsory floor counts
the addresses a program reads, an access's image over its domain, which the statement model
provides and the solver uses; a program reading a triangle of a dense array is not charged the
whole array. Both agreed with the user on 2026-12-27.

The nest of each reducing statement is its free axes outer and its reduction inner, the nest
PolyBench writes, by the order its extents are bound; `mttkrp` keeps its published nest, with the
reduction in the middle. The paper fixes no order beyond the nest itself.

## Testing decisions

- **The declaration is the test surface.** Each control is declared through `Program` and asked
  the queries above; no test reaches past the declaration into how a domain or a version is kept.
- **Random accepted declarations are the census.** Beyond the controls, random declarations the model accepts are asked to replay in statement order, to answer from the report at several capacities and to match plain loops for every count; a defect the controls hide appears in them by its declaration. [Adopted in ticket 04, whose reviews found in them a chain mis-stepped and a raise on an accepted declaration that no control showed.]
- **Enumeration is the independent reference.** For each control at small extents, plain loops
  written from the paper's own nest give the points, their addresses, the update whose value each
  read sees, each address's chain of versions and the work, and the declaration's answers are
  compared with them element for element. For LU at `N = 5`: thirty points, and the read of
  `A[i,k]` at `(k,i,j)` sees the update `(k−1,i,k)` for `k ≥ 1` and the input word for `k = 0`.
- **Ordered replay against hand references.** Statement order replays legally on every control,
  with values, and the outputs equal a plain-loop reference: an in-place LU and Cholesky without
  pivoting, Example 1's stencil, a fixed-tap filter, SYMM, a triangular sum; reads, writes and
  peak equal hand counts. Value-free replay counts the same. A trace that runs an update before
  the update whose value it reads is refused at that update, and so is one that overwrites a value
  a later reader still needs.
- **Refusals, one case per rule:** an offset that leaves its array (the stencil at a fixed
  boundary, which Example 1's domain avoids); a bound naming an inner or its own axis; a
  reduction whose output address no operand reads; a same-statement read whose first reader precedes
  its address's first update. Each names its rule.
- **Boundaries of the domain:** the diagonal of a triangular reduction, an outer coordinate whose
  inner domain is empty (a chain of no updates: the address keeps version 0 and is still an output at
  its input value, never stored), an uneven split `j < i + w`, and a window, the filter over `0 < i < N − 1`,
  where the rule is what keeps every offset access inside its array.
- **The analysis answers or names what it lacks.** `analyze_io` on every Table 2 row returns the
  compulsory floor and a reason naming the first feature it lacks; it never raises and never
  returns a capacity term. A4 and A5 replace that assertion row by row.
- **Nothing changes for the binary form.** Every existing test, count, schedule and replayed cost
  passes unchanged; the three module commands print the same numbers.
- **Retained witnesses.** The controls are declared once under `kernels/` beside `gemm`, `fusion`
  and `mttkrp`, and the enumeration cross-check is a program under `papers/notes/` that prints the
  counts it checks.

## Out of scope

A capacity term or tile for a general statement (A4), the three projections as transformations
(A5), a joint order for statements that interleave, statement groups and the multi-statement
theory (A6, A7), any permission to reorder a reduction (deferred with the contract),
an array written by two statements, which returns in statement order after the grouping
engine with the kernels' scaling statements and divisions, and interleaved waits for a joint
order, as LU with its division between two steps of its update does, non-injective or general affine accesses, a kernel read as a tensor as in Example 6's
direct convolution, and an `islpy` adapter (stage 13's later criteria),
symmetry and packed layouts (14), repeated programs (15), sparse and data-dependent accesses, and
distributed execution.

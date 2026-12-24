# 09/01: Choose the streaming axis before clipping

**What to build:** Generate a useful ordered reduction block when a short
extent hides a tie in the SOAP tile. [Spec 09](../../specs/09-analysis-and-ri.md)
· [original cut contract](../08-analyze-io/04-shared-products.md).

**Blocked by:** None.

**Status:** closed on 2026-12-24 at `abdea33`, its review recorded [below](#review-of-the-implementation). The implementation is `90b13a3..8fe9427`, one commit whose message was reworded once without a change of tree; the review's follow-up is `abdea33`, one commit of documentation and tests.

- [x] Reproduce the `f489f36...399d862` follow-up: MTTKRP `(8,2,8,8)`, `S=64`, equal continuous `j,k` sides of four. Ranking clipped sides streams `k` and cuts the entire `j` extent, peaking at 102.
- [x] Rank the reference reduction sides before clipping, in declared order on ties. Document numerical comparison and the difference from DaCe's sample substitution. Clip integer blocks for execution and avoid redundant full-axis cuts.
- [x] The generated supplied order streams `j` and cuts `k` by four. Replay under permission for `x` at 64 checks signed results, 896 transfers and peak 46. This is a candidate, not an asserted family winner.
- [x] Retain the equal-extent case, permission checks, legal lexicographic steps and the uncut alternatives. Record the reproduction, fix revision and checks here.

## Verification

The implementation is `90b13a3..8fe9427` and its follow-up `abdea33`. Run the [README commands](../../../README.md#run-the-examples) after an editable install; the package's tests also run with `PYTHONPATH=src`. At `abdea33` all **266 package tests** pass, the three module commands and the doctests included. `python papers/notes/strongest_budget.py --all` prints what it printed at `90b13a3`, which changes no package or note file after `399d862`; of two runs on the changed package one differed in a reported timing and one was identical.

**Reproduction at `90b13a3`.** MTTKRP `(8,2,8,8)`, `S=64`. The pair's fused tile is `(4, 4, 4, 8)` on `(i, j, k, l)` at `X=160`. Clipped for execution, the sides read `i` 4, `j` 2, `k` 4, `l` 8. Ranking the clipped sides gave `['k', 'j']`, so `k` streamed and the tile cut `{'j': 2}`: the whole extent of `j`, on the outermost reduction axis, hence one block. That order's trace is the uncut supplied box's own, operation for operation, 2,240 of them: 352 transfers, at peak 102 nested as the family nests a supplied box and 106 in the declared nesting. It does not fit 64 words.

**The fix.** `_ranked_reduction` sorts by the reference side before any extent clips it, the first on ties in declared reduction order. `_cut` clips for execution and derives a cut only where that side is above one and below the extent.

| MTTKRP | Capacity | Tile cut before | Tile cut after | Cut order replayed after | Selected, before and after |
|---|---:|---|---|---|---|
| `(8,2,8,8)` | 64 | `{'j': 2}`, one block | `{'k': 4}` | 896 transfers, peak 46, under permission for `x` | 464 in 46 words |
| `(8,1,8,8)` | 64 | none | `{'k': 4}` | 416 transfers, peak 46, recompute only | 264 in 46 words |
| `(8,8,2,8)` | 64 | `{'k': 2}`, on two values | none | none offered | 352 in 61 words |
| `(8,3,3,3)` | 64 | `{'k': 3}`, on three values | none | none offered | 114 in 31 words |
| `(8,3,3,3)` | 8 and 9 | `{'k': 2}` | `{'k': 2}` | unchanged; 99 recompute orders against 98 | 312 in 7 and 294 in 9 |
| `(8,8,8,8)` | 8 and 64 | `{'k': 2}` and `{'k': 4}` | the same | 9,152 in 8 and 3,776 in 46 | 5,248 in 7 and 1,344 in 57 |
| `(2,2,8,2)` | 64 | `{'j': 2}`, one block | `{'k': 4}` | 100 transfers, peak 10, no point repeated, both families | 56 in 24 words |

Three declarations outside MTTKRP show the same three effects.

| Declaration | Capacity | Tile cut before | Tile cut after | Cut order replayed, before and after | Selected, before and after |
|---|---:|---|---|---|---|
| `x[j,l,n] = v[n] w[j,l]`, then `u[i,j] = Σ_{l,n} x t[i,l]`, reduction `ln`, at `(2,2,8,2)` | 16 | `{'n': 2}` | `{'l': 2}` | 108 transfers in 10 words, then 68 in 11; both families | 38 in 11 words, the compulsory floor |
| The MTTKRP tensors at `(8,2,8,8)` with the reduction declared `kj` | 64 | `{'j': 2}` | none | 1,472 transfers in 42 words, recompute only, then none offered | 352 in 61 words |
| `y[j,l,m] = v[m] w[j,l]`, `x[j,l,m,p] = y q[p]`, `u[i,j] = Σ_{l,m,p} x t[i,l]`, reduction `lmp`, at `(2,2,8,8,2)` | 24 | `{'p': 2}` | none | 1,300 transfers in 10 words, both families, then none offered | 302 in 11 words |

**No selection moves.** Counting every generated order once and deriving the selection at every integer capacity compares **1,511** selections by traffic, peak and updates, and none differs. Of these, 1,068 are on fourteen MTTKRP shapes with `i` four or eight, a stratified sample of the ninety whose tile changes, from one word to the largest peak of any order, 201 at most; 265, 41 and 137 are on the three declarations above. The capacities where no generated order fits are the same before and after: 28, 9, 2 and 2. The first review compared 548 more rows of its own scan and the second 8,672 selections on 26 shapes with `i` one, two, four or eight, at every capacity up to the total word count, all alike. This is evidence, not a proof for every shape.

**The ticket's control.** At `(8,2,8,8)` and 64 words the generated supplied order is `u in boxes of i by 4, l by 8, x made in the block, k in blocks of 4`, nested `l` outside `i` as every supplied box is. Replayed with signed data under `{'x': True}` it moves 896 transfers, 640 reads and 256 writes, at peak 46 and 1,280 updates, 128 more than the prescribed 1,152 because two `i`-blocks make each `x`. Its outputs equal direct index sums over `(j, k)`, with entries of both signs. The strict rule refuses it: `cannot drop unsaved live word`. The reuse family is not offered it. It is not selected: the reuse family holds `u in boxes of i by 8, l by 4, x made in the box, w held for jk` at 464 transfers in 46 words. The peak of 46 is the family's; `Group.tile` itself carries the declared nesting and replays at 896 transfers and peak 50.

**What is retained.** Equal extents: `8⁴` at eight and 64 words keeps its cut, and the tests that pinned it still pass. A cut whose side equals the extent on a tile supplied by hand still starts a block at each value outside it, as `test_reuse_requires_every_read_of_a_word_in_the_same_box_and_reduction_block` in [`tests/test_schedules.py`](../../../tests/test_schedules.py) checks. Permission: the strict rule refuses the control, and `makes_once` reads a cut's outer axes as split. Legal lexicographic steps: each block of the control holds four consecutive steps, and every output word takes its 16 steps in declared order. The uncut box of the control's shape stays in the recompute family.

**The tests.** In [`tests/test_analyze.py`](../../../tests/test_analyze.py): `test_a_short_extent_hides_no_tie_in_the_reduction_sides` for the control, with an axis of one value; `test_a_tile_whose_side_covers_a_reduction_axis_cuts_nothing`; and `test_the_reduction_axis_with_the_largest_side_streams_whatever_the_declared_order` on the declaration of distinct sides, where `n` streams although it is declared inside `l`. Each fails on `90b13a3` at the tile itself. The three tests take under two seconds together.

**The pinned rule, read and run.** `SoapStatement.create_schedule` filters the solver's lengths to the reduction ranges and takes `np.argmax` of each with `Ss` substituted by 100. No extent enters there, and nothing in the pinned estimator rounds the inner tile afterwards: `init_decomposition` floors, ceils and clips at the global extent the local domain, which it derives from the outer tile. So upstream chooses what streams before any extent enters, as the package now does. Clipping the tile's own sides for execution is the package's rule, [decided with the tile](../08-analyze-io/02-projections-and-tile.md), and here follows the ranking. Four things differ.

| | Pinned `create_schedule` | The package |
|---|---|---|
| What is compared | each length at the sample `Ss = 100`, whatever the capacity in hand | the upper end of each certified enclosure at the report's capacity |
| How | a SymPy number where the reply is written in integers, `10**(2/3)` at the sample; a `Float` only for a decimal exponent | exact rationals |
| A tie | the first in the solver's variable order | the first in declared reduction order |
| Rounded for execution | `ceiling` of the local domain, then clipped at the extent | `floor` of the tile's own side, at least one, at most the extent |

Run in the reproduction's environment on the two recorded MTTKRP replies that reduce, both in [the record](../../../repro/upstream-soap/observed/mttkrp-open/mttkrp.json), the pinned rule streams `j`, as the records show and as the package ranks them: for `u` alone the lengths are `sqrt(Ss)` and `Ss**(1/4)`, unequal at every capacity; for the pair they are equal, a tie. The record stores `streaming` in place of the streamed length, so `j`'s was reconstructed from the tile's symmetry in `j`. The differences would show in two situations, neither on a recorded reply: lengths of different exponents that cross between the sample and the capacity, where `Ss**(1/3)` exceeds `Ss**(2/3)/8` at 100 and yields to it beyond 512 words; and a tie with the solver listing the reduction axes in another order, where `(i, k, j, l)` makes the pinned rule stream `k`.

**Adopt, adapt or replace**, for the `create_schedule` row of [09/09](09-dace-decisions.md).

| Decision | What | Why | Check |
|---|---|---|---|
| Adopt | choose the streamed axis before any extent enters | a short extent hid a tie | `test_a_short_extent_hides_no_tie_in_the_reduction_sides` |
| Adapt | compare at the report's capacity, not at one sample | a tile is proposed for the capacity in hand | the `_ranked_reduction` doctest and the test of distinct sides |
| Adapt | break ties in declared reduction order | the declaration, not the solver's listing, fixes the step order a block must keep | the same test and the `8⁴` tests |
| Adapt | clip the tile's own side for execution after ranking it | the pinned code rounds a different object, the local domain | the `_cut` doctest |
| Replace | no cut where the clipped side covers the axis | see the second rule [below](#decisions-taken-while-implementing) | `test_a_tile_whose_side_covers_a_reduction_axis_cuts_nothing` |

## Decisions taken while implementing

These extend the cut decision of [08/04](../08-analyze-io/04-shared-products.md#decisions-taken-while-implementing), which records the amendment and points here.

- **A clipped side that covers the axis cuts nothing, wherever the axis sits in the reduction.** The ticket asks to avoid redundant full-axis cuts, and names the outermost case by its reproduction. The rule is applied to an inner axis too. Outermost, the cut is one block, the uncut box's own trace. Inside, it is one block in each value of the reduction axes declared before it: it does not cut the axis it names, and it cuts those axes by one, which the tile does not ask for. With two reduction axes that is the axis that streams. With three it need not be: at `x[j,l,m,n] = v[l] w[j,m,n]`, then `u[i,j] = Σ_{m,l,n} x t[l,m]`, reduction `mln`, at `(2,2,8,2,2)` and 48 words, the sides read `n` 24, `l` 12 and `m` 1, `n` streams and a whole-extent cut of `l` by hand makes one block per value of `m`, two blocks at 52 transfers in 11 words, with `n` whole in each. The family loses a genuine order of lower peak and more traffic by this, and it is recorded as a loss, not as nothing. At `(8,8,2,8)` and 32 words the tile's box is `i` by 3 and `l` by 5: uncut it moves 560 transfers and needs 34 words, and its dropped cut order fits 32 words at 1,792 transfers. It was not selected at any capacity compared; the report selects 560 transfers in 28 words there. The alternative is to keep a cut whenever it yields more than one block; it is one condition in `_cut`, and it is not taken, because the order cuts axes that the tile does not cut, in the name of one it spans. A tile supplied by hand keeps that meaning for `makes_once`.
- **"Not a family winner" is shown by a fitting order of less traffic, not by a full selection.** `candidate()` at `(8,2,8,8)` counts 485 orders in about 31 seconds. The control exhibits the fitting 464-transfer order, and the one full selection a test makes is at `(2,2,8,2)`, where it takes 0.3 seconds.

## Open questions, not changed

- **A tie broken towards the axis that can be cut would offer one more order, and at the shape measured a dominated one.** With the MTTKRP tensors at `(8,2,8,8)` and the reduction declared `kj`, the sides of four on `k` and `j` tie, `k` streams by declared order, and `j`'s clipped side of two covers its extent, so no cut is derived. Under `kj` a block of four values of `k` with `j` whole is a run of consecutive steps, two blocks a box, and it cuts the axis the tile tiles without splitting the one it streams; the family offers it under neither declaration. Measured on the tile's box at 64 words, it never lowers the peak: against its own uncut box it costs 512 transfers in 61 words where that needs 352 in 61, and under the four span variants 704 against 576 in 46, 640 against 480 in 54 and 832 against 704 in 39. Under `jk` the derived cut splits `j` at every value and lowers the peak, 896 transfers in 46 words where the same box uncut needs 102. So the block rule's split of the streaming axis is what buys the peak. The ticket and the pinned rule both break the tie by order, and that is what is implemented.
- **With two reduction axes, a cut of the axis ranked second always splits the axis that streams**, the block rule of 08/04. With more, it splits the axes declared before the cut axis. On a chain with three reduction axes, `lmp`, at `(2,2,8,8,2)` and 24 words, the pair's tile reads `i` 6, `j` 1, `l` 1, `m` 12, `p` 12; `m` and `p` tie, `p` is second by declared order and its side covers its extent of two, so nothing is cut. Before, both families offered the cut of `p` at its whole extent at 1,300 transfers in 10 words; the report selects 302 in 11 words, and fits no generated order from 3 to 9 words, before and after.
- **The family depends on the declared reduction order** through both points above. Whether a derived cut should be allowed on the axis that makes a run of consecutive steps, whatever its rank, is a question for [12](../../specs/12-schedules.md).

**Limits, stated.** Every tile with two reduction axes that the three kernels derive, 224 of them at capacities from four words up, has equal sides on those axes, so there the ranking is decided by declared order alone; unequal sides are exercised by the test on the declaration above. Two sides may tie only inside one cell of the dyadic grid, 2⁻⁶⁴ wide; the upper end is monotone in the side, so distinct sides never trade places, and 20,000 random ordered pairs gave no tie and no inversion. The ranking proposes a candidate; replay decides its cost.

### Review of the implementation

The `code-review` skill was not installed. Two independent reviewers, each in a separate session and without modifying anything, read the change on both axes. What each found and what closed it is recorded here.

**First round: `90b13a3..d8f704d`**, the tree of `8fe9427`.

*Standards.* Five findings and no blocking one. The largest was an error of record: the docstring, a test comment, the glossary and the commit body said the pinned code clips the solver's lengths to the extents in `init_decomposition`. It does not; that method rounds the local domain, and nothing rounds the inner tile. Also found: the `_cut` docstring justified its rule by the outermost case alone; the glossary's fused-tile entry said the family offers the box once, which a tile that cuts nothing does not; "would tie" overstated what needs one cell of the grid; and the only exercise of unequal sides was an example built on a private helper.

*Spec.* Four findings. The ticket file was not updated by the implementation commit, which this record closes. The whole-extent rule goes beyond the ticket's wording on an inner axis: found defensible and consistent with `makes_once` and the existing test, and asked to be stated in the docstring and named here as a deliberate rule, as it is [above](#decisions-taken-while-implementing). The same rule adds cuts where none were derived, at an axis of one value, which was untested. The ticket's peak of 46 belongs to the family's nested order, not to `Group.tile`, which is stated [above](#verification).

*What the first reviewer verified by running.* The full suite on the reviewed commit; the reproduction at both nestings; the pinned code in its own environment, where the full pass on `ijk,jl,kl->il` at `(8,2,8,8)` gives `stream_dim j`, `inner_tile` is unchanged by `init_decomposition` and the local domain comes out `8, 2, 8, 8`; the ranking's claims on 1,697 certified tiles and 11,286 axis pairs from the kernels and 60 random two-statement programs, with no equal sides of different enclosures, no inversion, no tie and no enclosure missing its side; a scan of 225 MTTKRP shapes at 23 capacities; `candidate()` before and after on 548 differing rows, all alike; and the published numbers at `8⁴`, at `(8,3,3,3)` and in the note's table, all identical. It could not run the remaining 1,023 differing rows with `i` four or eight, which the comparisons at every capacity [above](#verification) sample and do not exhaust.

**What the first round closed.** The error of record is corrected in the docstring, the test comment and the glossary, and the implementation commit's message was reworded without a change of tree, so that `d8f704d` is `8fe9427`. The `_cut` docstring states a reason for an inner axis. The glossary says when the family offers a tile's box. The tie claim names one cell of the grid. The fabricated example is replaced by the test on a public declaration. An axis of one value is asserted.

**Second round: `8fe9427..ebc69b2`**, the follow-up before its last amendment. A first attempt to have the follow-up read again ended in a connection timeout and produced nothing; it is not counted. A fresh reviewer, briefed with the first round's findings, then found no blocking and no should-fix finding, and three nits, and confirmed every sentence the follow-up adds against the pinned code. The nits: the `_cut` docstring gave as the inner-axis reason a split of the axis that streams, which holds with two reduction axes and not with three; two blank lines followed the new test inside its class; and the commit body did not name the glossary correction and the assertion at an axis of one value. All three are closed by amending the follow-up, which is `abdea33` and differs from the tree reviewed by one docstring clause, one word of the glossary and one blank line. The reviewer corrected two things in the author's brief: the new public test cannot fail on the implementation commit, whose code the follow-up does not change, and does fail on `90b13a3`; and the selection of 480 transfers in 33 words begins at 33 words, not at 42. It also settled that the first reviewer's example at `(8,8,2,8)` and 32 words is exact: the tile's box there is `i` by 3 and `l` by 5, which the author's search had missed by trying three other widths.

| First-round finding | Closed |
|---|---|
| The pinned code described as clipping the inner tile | `abdea33`, in the docstring, the test comment and the glossary; `8fe9427` by rewording |
| `_cut` justified by the outermost case alone | `abdea33`, for both cases and for three reduction axes |
| "The family offers that box once" | `abdea33` |
| "Would tie" overstated | `abdea33` |
| Unequal sides exercised only on a private helper | `abdea33`: the public test |
| Ticket not updated | this record |
| Whole-extent rule beyond the ticket on an inner axis | `abdea33` for the docstring; [the decision](#decisions-taken-while-implementing) for the rule and its alternative |
| Added cuts at an axis of one value untested | `abdea33` |
| Peak 46 belongs to the family's order | [the control](#verification) |

*What the second reviewer verified by running.* The full suite; that `analyze.py` is the same at the implementation and the follow-up once docstrings are removed; the public test's figures, with the direct sums recomputed by hand; the tie claim on sides in one cell of the grid and in the next, and on equal sides reached through different radicands; the declared-order and three-axis declarations at every capacity to 400 and 430 words; two more declarations with three reduction axes at 100 capacities each, none changing a selection; and a sweep of 26 MTTKRP shapes with `i` one, two, four or eight at every capacity up to the total word count, 8,672 selections of which 6,573 have a tile that changed, with none differing and the counting helper matched to the public `candidate()` on 17 spot checks. It gave the reason the risk is narrow: the reference sides on `i`, `j` and `k` of MTTKRP are equal at every capacity checked, from three to 1,499 words at `8⁴`, so a cut the old code derived was one of three kinds, the cut the new code derives, the outermost cut that is the plain box's own trace, and the inner cut at a whole extent, the only trace the new family lacks. Thirteen swept shapes hold the third kind.

**Not covered by any of these comparisons.** Extents above eight, `i` extents of three, five, six and seven, declarations other than MTTKRP and the four named [above](#verification), and reports made with the optional solver, whose proposer may answer with another cover. No other kernel derives a cut tile: GEMM and fusion have one reduction axis in each statement. Whether a declaration among those not compared has a capacity at which an order the rule no longer derives was the selection is not excluded by enumeration. Both reviewers and the author agree that the code should stay as it is, and that the two questions [above](#open-questions-not-changed) belong to a later ticket.

# 09/01: Choose the streaming axis before clipping

**What to build:** Generate a useful ordered reduction block when a short
extent hides a tie in the SOAP tile. [Spec 09](../../specs/09-analysis-and-ri.md)
· [original cut contract](../08-analyze-io/04-shared-products.md).

**Blocked by:** None.

**Status:** closed on 2026-12-24 at `fad88fe`. The [initial review](#review-of-the-implementation) covered the ranking correction at `8fe9427` and follow-up at `abdea33`. Review of `90b13a3...1e786bf` reopened the ticket for [full-width blocks](#full-width-blocks).

- [x] Reproduce the `f489f36...399d862` follow-up: MTTKRP `(8,2,8,8)`, `S=64`, equal continuous `j,k` sides of four. Ranking clipped sides streams `k` and cuts the entire `j` extent, peaking at 102.
- [x] Rank the reference reduction sides before clipping, in declared order on ties. Document numerical comparison and the difference from DaCe's sample substitution. Clip integer blocks for execution and avoid redundant full-axis cuts.
- [x] The generated supplied order streams `j` and cuts `k` by four. Replay under permission for `x` at 64 checks signed results, 896 transfers and peak 46. This is a candidate, not an asserted family winner.
- [x] Retain the equal-extent case, permission checks, legal lexicographic steps and the uncut alternatives. Record the reproduction, fix revision and checks here.
- [x] Preserve a full inner side's distinct blocks. Replay the selected four-axis reduction under both recomputation rules and compare against direct signed sums.

## Verification

At `fad88fe`, `python -m unittest discover -s tests -v` passed **268 tests** after an editable install, including doctests, the module commands, both README examples and the optional solver checks. `python papers/notes/strongest_budget.py --all` passed the budget and schedule checks, including the hand-trace comparison at `8⁴`. See the [README commands](../../../README.md#run-the-examples).

### Full-width blocks

**Spec review of `90b13a3...1e786bf`.** The short-extent control passed. Suppressing every full-width cut, however, removed a winning schedule. For `x[j,k,h,m,l] = v[j,h,l] w[k,m,l]` and `u[i,l] = Σ_{j,k,h,m} t[i,j,k,h,m] x[j,k,h,m,l]`, take `(i,j,k,h,m,l) = (2,2,2,2,8,4)` and `S=64`. The fused sides are `(4,2,2,2,2,8)`. All four reduction sides tie; `j` streams and the second side spans `k`. For a supplied `2 × 4` box, the uncut order needs 80 words. One block per `j` gives the consecutive steps `[0,32)` and `[32,64)` and fits.

| Revision | Selected box | Reads | Writes | Transfers | Peak | Updates |
|---|---|---:|---:|---:|---:|---:|
| `90b13a3` | `2 × 4`, `k` by two | 280 | 16 | 296 | 48 | 768 |
| `1e786bf` | `2 × 2`, uncut | 336 | 8 | 344 | 42 | 768 |
| `fad88fe` | `2 × 4`, `j` by one | 280 | 16 | 296 | 48 | 768 |

These are family minima under both `recomputation=False` and `True`. The certified lower bound is 216. In [`tests/test_analyze.py`](../../../tests/test_analyze.py), `test_a_full_inner_side_preserves_the_cheaper_outer_partition` failed at 344 under both rules before the fix. It now replays both selected traces at 64 words and checks signed outputs against direct sums.

**Why the replacement is exact.** [`BoxOrder.blocks`](../../../src/deinsum/schedules.py) starts each full-width run at the next tuple of outer indices. Let `a` be the nearest preceding axis of extent greater than one. All axes between `a` and the full axis have extent one. Taking one value of `a` and all following axes therefore gives exactly the same start and end steps, in the same order. The emitter groups and the varying axes checked by `makes_once` coincide. If there is no such `a`, the uncut box already gives the only block. The test on `jmk` compares entire traces for `m=1` and `m=2`; the `jk` and `ln` controls check both ways to get a single block.

**Standards review of `90b13a3...1e786bf`.** Corrected the raw solver lengths and the pinned handling of non-reduction axes below. The split depends on declared nesting, as the unequal-side `ln` case shows. The handoff states permission to repeat `x` for the 896-transfer order. The small MTTKRP and `ln` selections now replay with signed inputs at the report's capacity; the tests share the cut-order helper and name the uncut supplied box correctly.

### Streaming and execution

**Reproduction at `90b13a3`.** MTTKRP `(8,2,8,8)`, `S=64`. The pair's fused tile is `(4, 4, 4, 8)` on `(i, j, k, l)` at `X=160`. Clipped for execution, the sides read `i` 4, `j` 2, `k` 4, `l` 8. Ranking the clipped sides gave `['k', 'j']`, so `k` streamed and the tile cut `{'j': 2}`: the whole extent of `j`, on the outermost reduction axis, hence one block. That order's trace is the uncut supplied box's own, operation for operation, 2,240 of them: 352 transfers, at peak 102 nested as the family nests a supplied box and 106 in the declared nesting. It does not fit 64 words.

**The fix.** `_ranked_reduction` sorts by the reference side before any extent clips it, the first on ties in declared reduction order. `_cut` clips the second side for execution. It keeps partial sides above one and represents distinct full-width blocks by their outer cut. The tables compare `90b13a3` with `fad88fe` under the default rule. For each restored inner cut, the generated trace matched the hand-supplied full-width trace move for move.

| MTTKRP | Capacity | Tile cut before | Tile cut after | Cut order replayed after | Selected, before and after |
|---|---:|---|---|---|---|
| `(8,2,8,8)` | 64 | `{'j': 2}`, one block | `{'k': 4}` | 896 transfers, peak 46, under permission for `x` | 464 in 46 words |
| `(8,1,8,8)` | 64 | none | `{'k': 4}` | 416 transfers, peak 46, recompute only | 264 in 46 words |
| `(8,8,2,8)` | 64 | `{'k': 2}`, on two values | `{'j': 1}` | 1,472 in 42 words, recompute only | 352 in 61 words |
| `(8,3,3,3)` | 64 | `{'k': 3}`, on three values | `{'j': 1}` | 264 in 21 words, recompute only | 114 in 31 words |
| `(8,3,3,3)` | 8 and 9 | `{'k': 2}` | `{'k': 2}` | unchanged; 99 recompute orders against 98 | 312 in 7 and 294 in 9 |
| `(8,8,8,8)` | 8 and 64 | `{'k': 2}` and `{'k': 4}` | the same | 9,152 in 8 and 3,776 in 46 | 5,248 in 7 and 1,344 in 57 |
| `(2,2,8,2)` | 64 | `{'j': 2}`, one block | `{'k': 4}` | 100 transfers, peak 10, no point repeated, both families | 56 in 24 words |

Three further declarations exercise unequal sides, reversed reduction order and a longer chain.

| Declaration | Capacity | Tile cut before | Tile cut after | Cut order replayed, before and after | Selected, before and after |
|---|---:|---|---|---|---|
| `x[j,l,n] = v[n] w[j,l]`, then `u[i,j] = Σ_{l,n} x t[i,l]`, reduction `ln`, at `(2,2,8,2)` | 16 | `{'n': 2}` | `{'l': 2}` | 108 transfers in 10 words, then 68 in 11; both families | 38 in 11 words, the compulsory floor |
| The MTTKRP tensors at `(8,2,8,8)` with the reduction declared `kj` | 64 | `{'j': 2}` | `{'k': 1}` | 1,472 transfers in 42 words, recompute only | 352 in 61 words |
| `y[j,l,m] = v[m] w[j,l]`, `x[j,l,m,p] = y q[p]`, `u[i,j] = Σ_{l,m,p} x t[i,l]`, reduction `lmp`, at `(2,2,8,8,2)` | 24 | `{'p': 2}` | `{'m': 1}` | 1,300 transfers in 10 words, both families | 302 in 11 words |

**Scope of the original sweeps.** The original author compared 1,511 selections at `90b13a3` and the initial fix: 1,068 on fourteen MTTKRP shapes and 265, 41 and 137 on the three declarations above. The initial reviews compared 548 and 8,672 more. None changed in those samples. They missed the four-axis reduction [above](#full-width-blocks). The amended results use those earlier measurements for unaffected orders and fresh replays of the restored partitions.

**The ticket's control.** At `(8,2,8,8)` and 64 words the generated supplied order is `u in boxes of i by 4, l by 8, x made in the block, k in blocks of 4`, nested `l` outside `i` as every supplied box is. Replayed with signed data under `{'x': True}` it moves 896 transfers, 640 reads and 256 writes, at peak 46 and 1,280 updates, 128 more than the prescribed 1,152 because two `i`-blocks make each `x`. Its outputs equal direct index sums over `(j, k)`, with entries of both signs. The strict rule refuses it: `cannot drop unsaved live word`. The reuse family is not offered it. It is not selected: the reuse family holds `u in boxes of i by 8, l by 4, x made in the box, w held for jk` at 464 transfers in 46 words. The peak of 46 is the family's; `Group.tile` itself carries the declared nesting and replays at 896 transfers and peak 50.

**What is retained.** Equal extents: `8⁴` at eight and 64 words keeps its cut, and the tests that pinned it still pass. A cut whose side equals the extent on a tile supplied by hand still starts a block at each value outside it, as `test_reuse_requires_every_read_of_a_word_in_the_same_box_and_reduction_block` in [`tests/test_schedules.py`](../../../tests/test_schedules.py) checks. Permission: the strict rule refuses the control, and `makes_once` reads a cut's outer axes as split. Legal lexicographic steps: each block of the control holds four consecutive steps, and every output word takes its 16 steps in declared order. The uncut box of the control's shape stays in the recompute family.

**The tests.** In [`tests/test_analyze.py`](../../../tests/test_analyze.py): `test_a_short_extent_hides_no_tie_in_the_reduction_sides` covers the control and a unit extent; `test_a_full_inner_side_keeps_only_distinct_reduction_blocks` checks the cut and uncut alternatives; `test_the_reduction_axis_with_the_largest_side_streams_whatever_the_declared_order` checks distinct sides, where `n` streams although it is declared inside `l`.

**The pinned rule, read and run.** `SoapStatement.create_schedule` chooses what streams before any extent enters. `init_decomposition` rounds and clips the local domain derived from the outer tile. Clipping the inner tile's own sides for execution is the package's rule, [decided with the tile](../08-analyze-io/02-projections-and-tile.md), and follows ranking.

| | Pinned `create_schedule` | The package |
|---|---|---|
| Eligible axes with reductions | set all non-reduction lengths to one before `np.argmax` | rank only declared reduction axes |
| What is compared | each length at the sample `Ss = 100`, whatever the capacity in hand | the upper end of each certified enclosure at the report's capacity |
| How | a SymPy number where the reply is written in integers, `10**(2/3)` at the sample; a `Float` only for a decimal exponent | exact rationals |
| A tie | the first in the solver's variable order | the first in declared reduction order |
| Rounded for execution | `ceiling` of the local domain, then clipped at the extent | `floor` of the tile's own side, at least one, at most the extent |

The [raw MTTKRP replies](../../../repro/upstream-soap/observed/mttkrp-open/mttkrp.json) give `inner_tile` before the `streaming` substitution. In `(i,j,k,l)` order, `u` alone has `(sqrt(S), S**(1/4), S**(1/4), sqrt(S))` (line 594); the pair has `(S**(1/3), S**(1/3), S**(1/3), S**(2/3)/2)` (line 816). Both tie on `j,k` and the pinned code streams `j`. With variables `i,j,k`, reduction `jk` and sides `Ss,1,1`, the pinned code instead selects the free axis `i` after substitution; the package ranks `j` first. The rules can also differ when lengths cross between the sample and the requested capacity, or solver order reverses a tie.

**Adopt, adapt or replace**, for the `create_schedule` row of [09/09](09-dace-decisions.md).

| Decision | What | Why | Check |
|---|---|---|---|
| Adopt | choose the streamed axis before any extent enters | a short extent hid a tie | `test_a_short_extent_hides_no_tie_in_the_reduction_sides` |
| Adapt | compare at the report's capacity, not at one sample | a tile is proposed for the capacity in hand | the `_ranked_reduction` doctest and the test of distinct sides |
| Adapt | break ties in declared reduction order | the declaration, not the solver's listing, fixes the step order a block must keep | the same test and the `8⁴` tests |
| Adapt | clip the tile's own side for execution after ranking it | the pinned code rounds a different object, the local domain | the `_cut` doctest |
| Replace | rank only reduction axes | a free axis at one cannot stream a reduction | pinned `i,j,k` control above |
| Adapt | express full sides by the actual block partition | skipping a distinct partition can lose the cheapest box | `test_a_full_inner_side_preserves_the_cheaper_outer_partition` |

## Decisions taken while implementing

These extend the cut decision of [08/04](../08-analyze-io/04-shared-products.md#decisions-taken-while-implementing), which records the amendment and points here.

- **Keep a full side's partition if it has several blocks.** This supersedes `abdea33`'s suppression of all full sides. At `(8,8,2,8), S=32` with permission for `x`, the supplied `3 × 5` box needs 34 words uncut. Taking one `j` per block restores a fit at 1,792 transfers in 22 words. A different box still wins at 560 transfers in 28 words. The [four-axis control](#full-width-blocks) shows why the family must keep the partition even when it loses on this example.
- **Check an expensive candidate against a cheaper legal witness.** At `(8,2,8,8)` the test replays the 464-transfer supplied box under the strict rule to disprove selection of the 896-transfer order. It counts and independently replays the family's selection at `(2,2,8,2)`.

## Open questions, not changed

- **Which other legal cuts should the family try?** At `(8,2,8,8), S=64` with reduction `kj`, the reference streams `k`. A full `j` gives one block per `k`. Four `k` values with `j` whole would also be consecutive; that alternative costs 512 transfers in 61 words where the uncut box needs 352 in 61, both with permission for `x`. Trying other widths or axes belongs to [12](../../specs/12-schedules.md).
- **When does splitting the streamed axis help?** The proposed block splits a varying streamed axis only if it precedes the second-ranked axis in declared order. For `jk`, grouping four `k` values in each `j` lowers the control's peak from 102 to 46. For `ln`, `n` streams inside the cut `l` and stays whole. In `lmp`, grouping all of `p` splits both `l` and `m`, expressed as `m` by one. The reference ranks sides; the declaration fixes which steps are consecutive.

**Limits of the ranking check.** All 224 two-reduction-axis tiles in the original kernel sample had equal sides on those axes, so the declared order alone broke the ties. The `ln` test exercises unequal sides. The upper endpoint is monotone in the side; distinct sides never trade places but can tie inside one cell of the dyadic grid, 2⁻⁶⁴ wide. The original check of 20,000 random ordered pairs gave no tie and no inversion. The ranking proposes a candidate; replay decides its cost.

### Review of the implementation

The `code-review` skill was not installed. Two independent reviewers, each in a separate session and without modifying anything, read the change on both axes. What each found and what closed it is recorded here.

**First round: `90b13a3..d8f704d`**, the tree of `8fe9427`.

*Standards.* Five findings and no blocking one. The largest was an error of record: the docstring, a test comment, the glossary and the commit body said the pinned code clips the solver's lengths to the extents in `init_decomposition`. It does not; that method rounds the local domain, and nothing rounds the inner tile. Also found: the `_cut` docstring justified its rule by the outermost case alone; the glossary's fused-tile entry said the family offers the box once, which a tile that cuts nothing does not; "would tie" overstated what needs one cell of the grid; and the only exercise of unequal sides was an example built on a private helper.

*Spec.* Four findings. The implementation commit lacked a ticket update. The first review accepted suppression of full inner sides as a documented extension; the [four-axis counterexample](#full-width-blocks) later reversed that decision. Ranking before clipping could add a cut when a streamed axis had one value, which was untested. The ticket's peak of 46 belongs to the family's nested order, not to `Group.tile`, as stated [above](#verification).

*What the first reviewer verified by running.* The full suite on the reviewed commit; the reproduction at both nestings; the pinned code in its own environment, where the full pass on `ijk,jl,kl->il` at `(8,2,8,8)` gives `stream_dim j`, `inner_tile` is unchanged by `init_decomposition` and the local domain comes out `8, 2, 8, 8`; the ranking's claims on 1,697 certified tiles and 11,286 axis pairs from the kernels and 60 random two-statement programs, with no equal sides of different enclosures, no inversion, no tie and no enclosure missing its side; a scan of 225 MTTKRP shapes at 23 capacities; `candidate()` before and after on 548 differing rows, all alike; and the published numbers at `8⁴`, at `(8,3,3,3)` and in the note's table, all identical. It could not run the remaining 1,023 differing rows with `i` four or eight, which the comparisons at every capacity [above](#verification) sample and do not exhaust.

**What the first round closed.** The error of record is corrected in the docstring, the test comment and the glossary, and the implementation commit's message was reworded without a change of tree, so that `d8f704d` is `8fe9427`. The `_cut` docstring states a reason for an inner axis. The glossary says when the family offers a tile's box. The tie claim names one cell of the grid. The fabricated example is replaced by the test on a public declaration. An axis of one value is asserted.

**Second round: `8fe9427..ebc69b2`**, the follow-up before its last amendment. The reviewer flagged the `_cut` docstring's generalization from a streamed axis outside the proposed block, an extra blank line and an incomplete commit body. The follow-up `abdea33` addressed all three. The reviewer also verified that the unequal-side test failed on `90b13a3`, that the selection of 480 transfers in 33 words begins at 33 words, and that the tile's box at `(8,8,2,8)` and 32 words is `i` by 3 and `l` by 5.

| First-round finding | Closed |
|---|---|
| The pinned code described as clipping the inner tile | `abdea33`, in the docstring, the test comment and the glossary; `8fe9427` by rewording |
| `_cut` justified by the outermost case alone | `abdea33`, for both cases and for three reduction axes |
| "The family offers that box once" | `abdea33` |
| "Would tie" overstated | `abdea33` |
| Unequal sides exercised only on a private helper | `abdea33`: the public test |
| Ticket not updated | this record |
| Whole-extent rule beyond the ticket on an inner axis | `abdea33` documented the initial choice; `fad88fe` [restored distinct partitions](#full-width-blocks) |
| Added cuts at an axis of one value untested | `abdea33` |
| Peak 46 belongs to the family's order | [the control](#verification) |

*What the second reviewer verified by running.* The full suite; that `analyze.py` is the same at the implementation and the follow-up once docstrings are removed; the public test's figures, with the direct sums recomputed by hand; the tie claim on sides in one cell of the grid and in the next, and on equal sides reached through different radicands; the declared-order and three-axis declarations at every capacity to 400 and 430 words; two more declarations with three reduction axes at 100 capacities each, none changing a selection; and a sweep of 26 MTTKRP shapes with `i` one, two, four or eight at every capacity up to the total word count, 8,672 selections of which 6,573 have a tile that changed, with none differing and the counting helper matched to the public `candidate()` on 17 spot checks. It gave the reason the risk is narrow: the reference sides on `i`, `j` and `k` of MTTKRP are equal at every capacity checked, from three to 1,499 words at `8⁴`, so a cut the old code derived was one of three kinds, the cut the new code derives, the outermost cut that is the plain box's own trace, and the inner cut at a whole extent, the only trace the new family lacks. Thirteen swept shapes hold the third kind.

**Limits of the initial comparisons.** The sweeps omitted extents above eight, `i` extents of three, five, six and seven, most other declarations and reports made with the optional solver. GEMM and fusion have one reduction axis per statement. The [subsequent review](#full-width-blocks) found the missing selection outside the sample and superseded the initial recommendation to suppress full inner cuts.

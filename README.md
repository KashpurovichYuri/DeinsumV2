# Sequential I/O for ordered tensor contractions

Deinsum's method with a fresh API: automatic I/O analysis for tensor contractions, where every claim comes as a lower bound, an executable schedule and an independent replay.

Declare a scalar program once. Compare what **every** legal schedule must transfer with what **one** concrete schedule actually transfers. Fast memory starts empty; inputs, final stores and capacity are measured in scalar words. See the [glossary](GLOSSARY.md) for the model.

## Run the examples

Use Python 3.10 or later. From the repository root, install once in your environment:

```sh
python -m pip install -e .
python -m deinsum gemm
python -m deinsum fusion
python -m deinsum mttkrp
python -m unittest discover -s tests -v
```

| Walkthrough | Compare |
|---|---|
| [GEMM](papers/notes/gemm.pdf) | The tiny peak histogram over 2,520 legal orders and a six-word, 12-transfer witness. At size eight and capacity eight: the phase count bounds every schedule below by 368 at budget 24 and by 374 at the strongest integer budget 19; the tiled schedule moves 576. |
| [Two-statement fusion](papers/notes/fusion.pdf) | Storing the intermediate versus consuming it immediately. With all extents two, 14 transfers are attainable at six words; an independent enumeration checks 3,516 attaining orders out of 92,400. Making `h` again does not help this single consumer: a redundant pass adds two updates and no read, and making `h` again after a split costs 24 transfers against 22 for storing and reloading it. |
| [MTTKRP](papers/notes/mttkrp.pdf) | With all extents two: 20 transfers at eleven words and 21 at ten under either rule, and eleven is the threshold under both by an exhaustive search at these extents. At all extents eight and capacity eight, three phase counts bound traffic below by 2,498 for every trace that makes each `x` once, by 1,551 for every trace, and by 3,212 only for a trace whose every consumed `x` is made in its consumer's counting phase, a premise that none of the compared schedules meets. [Research note 4](papers/notes/recomputation.pdf) derives the three counts and proves that the compulsory-traffic threshold is the same under both rules whenever each intermediate word is read by at most one update, a premise MTTKRP lacks. Of the hand schedules that `python -m deinsum mttkrp` compares, storing `x` and tiling `u` 2×2 moves 5,248 at capacity eight and making `x` again in a 4×1 box moves 5,312 there; a schedule that makes `x` again first wins at ten, loses at eleven and twelve, and wins at every capacity tried from thirteen up. |

## Use your own declaration

Order each access's labels by tensor dimension. Each label selects a statement iteration coordinate; accesses to the same tensor must agree on its ordered shape. For example, `A[i,k]` and `A[k,j]` can read one square matrix. Give each statement its reduction axes in the required order. The two-operand `Statement` always reads the address it writes. A fresh result starts at zero and costs no read; a statement whose output array is named in `in_place` beside `outputs` updates that program input in place instead: where the statement accumulates, each address's first step reads its current value, one word, which makes an earlier statement reading the array a reader whose reads the updates wait for, and where it assigns, it overwrites the address without reading it. Inputs and outputs use the tensor's declared dimension order. A scalar has shape `()` and is returned as a number.

A statement may also be declared by keywords, `Statement(output=…, operands=(…), reduction=…, function=…)`, with one or more operand **components** and an optional pure `function(*operands)`, which numerical replay applies in exact arithmetic and the I/O analysis never inspects. Without a function the statement is the n-ary multiply–accumulate `previous + ∏ operands`, so two operands declare what the positional form does; it reads its accumulator implicitly and does not list its output, and the positional form, being that multiply–accumulate, takes no `function` argument at all. With a function it assigns, replacing the address's version, unless the output's access is among the operands: that operand then reads the previous version as an accumulator does, and a function that reduces without reading its output is refused. `Access(name, axes, offsets=())` adds one integer **offset** per tensor dimension, as `I[i+1]` adds one on `i`; no offsets is zero on every dimension. An array some access offsets has its shape stated once by the caller, `Program(..., shapes={"I": (N,)})`, and every access of it must lie inside the array at every point of the domain, which the bounds of the domain decide without a visit: an access that leaves is refused by name, as the filter's `I[i+1]` is over the full extent `i < N`. Every address of a fresh array is written by some update, so every address a read names is written or is an input's; a declaration leaving an address unwritten is refused, naming it, and an array updated in place may keep such addresses at their input value. A statement's domain is rectangular over the extents unless `Statement(..., order=..., bounds=...)` rules it: `order` is the statement's loop order, a permutation of its axes, and `bounds` maps an axis to a half-open pair `(lower, upper)`, each an integer or a sum of the axes around it in the loop order (lowercase), of extents (uppercase) and of constants, joined by `+` or `-`, cut to the extent. So `bounds={"k": (0, "i+1")}` declares TRMM's triangular reduction `k ≤ i`, `bounds={"j": (0, "i+W")}` an uneven split by an extent no axis names, and `bounds={"i": (1, "I-1")}` the window `0 < i < N − 1` that keeps a three-tap filter's shifted reads inside its signal. A rule naming its own axis or an inner one is refused as not a loop nest, naming the axis and the loop order. A kernel read as a tensor, as the paper's Example 6 reads `I[…+a,…]` with `a` a loop variable, cannot be declared: an access selects one loop coordinate per dimension plus a constant, so there is nothing to write and nothing to refuse. The paper's §5.3 rule, a projection that bounds the overlap of a non-injective access, is the way in; the [SOAP restatement](papers/notes/soap-restatement.md) records it.

```python
from deinsum import Access, Program, Statement, replay, trace_in_statement_order

dot = Statement(Access("left", "r"), Access("right", "r"), Access("answer", ""), "r")
program = Program({"r": 2}, [dot], outputs=("answer",))
trace = trace_in_statement_order(program)
run = replay(program, {"left": [2, -3], "right": [4, 5]}, capacity=3, trace=trace)
assert run.outputs == {"answer": -7}
assert (run.reads, run.writes, run.peak) == (4, 1, 3)
```

Use `gemm`, `fusion`, `mttkrp`, `two_mm`, `three_mm`, `deinsum_chain`, `ri_tk`, `syrk`, `symm`, `symmetrized_product`, `st1`, `fixed_tap_filter`, `trmm`, `triangular_sum`, `uneven_split`, `short_inner` or `three_tap_filter` to obtain the published declarations. Each returns the same `Program` as above, and the last statement's result is its only output. 2MM, 3MM and the §II chain are chain controls, SYRK and SYMM are SOAP's Table 2 rows of one statement, the symmetrized product is a control of several operands that no row compares with, `st1` is Figure 2's assignment with offsets, the two-tap filter is the fixed-tap control of Table 2's last row, the ruled controls declare a domain rule (TRMM, SOAP's row of a triangular reduction, and four boundaries of a ruled domain), and RI-TK is the first variation of the RI program, declared beside the controls. 2MM, the §II chain and RI-TK lie on the paths the pinned reproduction took for them: its records under `repro/upstream-soap/observed/` spell the same contractions, up to the order of the operands and of the chain's result indices. 3MM, SYRK, SYMM, the symmetrized product, `st1` and the filter have no record and are declared on their standard shapes.

| Declaration | Statements | Parameters, each an extent |
|---|---|---|
| `two_mm` | `X = A·B` as `ij,jk->ik`, then `C = X·D` as `ik,kl->il` | `i, j, k, l` |
| `three_mm` | `X = A·B`, `Y = X·D` and `C = Y·E` as `ij,jk->ik`, `ik,kl->il`, `il,lm->im` | `i, j, k, l, m` |
| `deinsum_chain` | Deinsum's §II chain: `X[j,k,a] = J[j,a]·K[k,a]` as `ja,ka->jka`, `Y = Σⱼₖ T·X` as `ijk,jka->ia`, `Z = Y·L` as `ia,al->il` | `i, j, k, a, l` |
| `ri_tk` | the first RI variation: `B[i,m,p] = Σₛ C[i,s]·X[m,s,p]` as `is,msp->imp`, then `K[m,n] = Σₚᵢ B[i,m,p]·B[i,n,p]` as `imp,inp->mn`, the same `B` through both operands as the benchmark contract reads it, which agrees on `B`'s shape only when the two AO axes have one extent, so `m` is the extent of both `m` and `n` | `i, m, s, p` |
| `syrk` | `C[i,j] = Σₖ A[i,k]·A[j,k]` as `ik,jk->ij`, with `A` of shape `n` by `m` | `m, n` |
| `symm` | `C[i,j] = Σₖ A[i,k]·B[k,j]` as `ik,kj->ij`, with `A` square and symmetric, of shape `m` by `m`, and `B` and `C` of shape `m` by `n`: the kernel's `M²N` multiply–accumulates in one statement, where PolyBench's kernel reads only the lower triangle of `A` and scales `C` by `β`; those statements are omitted until several statements can write one array | `m, n` |
| `symmetrized_product` | `C[i,j] += A[i,k]·B[k,j] + B[i,k]·A[k,j]`, five operands with `C[i,j]` among them and a function; the four accesses force one extent on `i`, `j` and `k`; a control of several operands, compared with no Table 2 row | `n` |
| `st1` | Figure 2's `St1`: `C[i,j] = (A[i] + A[i+1])·(B[j] + B[j+1])`, an assignment with offsets and no reduction; `A` has `n + 1` words and `B` has `m + 1` | `n, m` |
| `fixed_tap_filter` | `O[i] = k₀·I[i] + k₁·I[i+1]` over `i < N − 1`, the two taps scalar inputs and `I` of `N` words; over the full extent the declaration is refused | `n` |
| `trmm` | SOAP's Table 2 row: `C[i,j] = Σ_{k≤i} A[i,k]·B[k,j]` by the rule `k < i+1`, with `A` of shape `m` by `m` and `B` and `C` of shape `m` by `n`; of work `n·M(M+1)/2` and floor `M(M+1)/2 + 2MN`, A's triangle being read and B and C whole | `m, n` |
| `triangular_sum` | `s[i] = Σ_{j≤i} a[i,j]·b[j]` by the rule `j < i+1`, the diagonal at which every chain ends; of work `N(N+1)/2` | `n` |
| `uneven_split` | `s[i] = Σ_{j<i+w} a[i,j]·b[j]` by the rule `j < i+W`, `w` an extent no axis names, cut at `N`; of work `Σᵢ min(i+w, N)` | `n, w` |
| `short_inner` | `s[i] = Σ_{j<i−2} a[i,j]·b[j]` by the rule `j < i−2`, in place: the inner loop is empty at `i < 3`, so `s[0..2]` keep their input value, are still outputs and are not stored; of work `Σᵢ max(i−2, 0)` | `n` |
| `three_tap_filter` | `O[i−1] = k₋₁·I[i−1] + k₀·I[i] + k₁·I[i+1]` over the window `0 < i < N − 1`, the rule `1 <= i < I−1`, the three taps scalar inputs and `I` of `N` words; over the full extent `I[i−1]` leaves `I` and the declaration is refused | `n` |

A statement runs in its default loop order, which a declaration fixes by the order it binds its extents in, or in the `order` it declares. These declarations bind them so that every reducing statement nests its free axes outermost and its reduction innermost: the nest PolyBench writes for 2MM, 3MM, SYRK, SYMM and TRMM, so that statement order is the paper's program. `program.loop_order(name)` names it. A ruled domain is declared, not enumerated: `program.points` yield lazily in loop order, `program.work_of` counts the domain in closed form at any extents, `program.chain_length` gives an address's number of updates (none for an address a rule leaves unwritten), and `program.compulsory` counts the addresses a ruled access selects, a triangle of a dense array not being charged whole. An image whose projection a rule cannot read is enumerated address by address, which `program.enumerated_images` lists, and so is the floor of an array where a count is refused or a union of its images exceeds a budget of terms; each access the floor takes by visiting is listed the same way. Statement order taken as one group keeps each intermediate resident, so `two_mm(2, 3, 5, 7)` moves the compulsory 70 words at a peak of 42; released between statements it stores and reloads `X`, moving 90 words at a peak of 37. [Spec 13](.scratch/specs/13-domains-and-accesses.md#the-controls-soaps-table-2) lists the SOAP term each control is to reproduce.

| Operation | Question answered | Scope |
|---|---|---|
| `replay` | Is this trace legal under a recomputation rule, and what does it transfer and execute? | Checks one explicit trace. `True` (the default) lets intermediates be discarded and made again, `False` computes every point once, and a mapping permits only the intermediates it maps to `True`. Final outputs are always computed once. Returns outputs, reads, writes, peak and executed updates. Pass `None` for the inputs to check legality and count without values; `outputs` is then `None`. `resident_at_peak` and `peak_at` name the words resident when the peak was first reached and the operation that reached them. |
| `three_projection_bound` | Do the two operands and the result of a chosen statement cover each index at least twice? | If so, and the tensors are distinct, their three projections give a phase bound at a stated budget, `3S` by default. It counts every creation of an intermediate among them, so it covers every trace under `False` and, under permission, only the traces that make that intermediate once. This checks one proof; [the upstream SOAP milestone](.scratch/specs/06-upstream-soap.md) addresses selection of projections and statement groups. |
| `WorkCap`, `uncovered_axes` | How much work can a tile do on a budget of `X` words? | A **cover** weights the projections of a domain so that every axis carries total weight at least one. Its cap `∏(w·X/α)^w` is floored in exact integer arithmetic, and `αS/(α−1)` is the budget of least intensity. In floating point the fused MTTKRP cap floors to 15 at `X=20`; exactly, it is 16. |
| `optimal_cover`, `cover_family`, `Cover.certify`, `tensor_weights`, `tile_constants`, `cover_proposer`, `VertexProposer`, `HighsProposer` | Which cover bounds a statement's work, and who proposed it? | The incidence of the statement's accesses goes to a **cover proposer**: the default enumerates the vertices of the cover problem and its dual exactly, and an adapter to SciPy's HiGHS sits behind the optional extra `solver` (`python -m pip install 'deinsum[solver]'`). The package admits a pair of weights and tile lengths only through the exact check `Eᵀw ≥ h`, `Ee ≤ 1`, `Σw = hᵀe` in rationals, refuses a pair that fails and never repairs it; the certificate names the proposer. Weights are summed by tensor over the union of its charged addresses, so the matrix square's three half weights become `(1, 1/2)` on `(A, C)`. The exponent is not the constant: among covers of one weight the most spread is tightest, `X²/16` against `X²/4` on the four-term control. `cover_family` adds the equal half weights when they cover, since at a small budget a looser cover can give the smaller work cap. |
| `phase_bound`, `phase_bounds`, `cover_counts`, `group_counts` | Which counts apply at this capacity? | `PhaseBound.scope` states the premises. Unless given `X`, the search maximizes `term` before applying the compulsory floor to obtain `value`. `stop` identifies the stopping proof: work fits, a falling envelope, a linear closed form or a walk of step endpoints. Each `classes` entry lists access weights, their sums by tensor and the cap floor at `X`; `last_phase` is the work left after filling the counted full phases. [Proof and reproducible tables](papers/notes/certified-covers.pdf). |
| `phase_local_holds` | Does this trace meet the premise of the conditional bound at this budget? | Cuts the trace by the same marks and reports whether every consumed product was made in its consumer's phase; it refuses a statement that has no conditional count. It reads moves and updates; only `replay` checks that the trace is legal. |
| `trace_in_statement_order`, `emit_moves_for_grouped_updates` | Which memory moves implement this order? | Constructs a witness to try; `schedule_in_statement_order` remains an alias of the first until the milestone's review, under its former flag `release_between_statements`. The emitter takes a complete legal order split into **groups**: a word stays resident from its first to its last touch in its group, narrowed by `hold`, a **span** of axes per tensor. At a split, the `recomputation` rule decides whether an intermediate that a later group only defines again is stored. Pass the trace to `replay` to check dependencies, numerical outputs, capacity and traffic. |
| `box_updates` | Which updates of one statement lie in a clipped box of its free axes? | An order, visited reduction step by reduction step in the declared order, so every output word gets its steps in order wherever the box lies. It emits no moves: give it to the emitter as one group. |
| `replay_candidates` | What does each named candidate cost at one capacity? | Replays every candidate at that capacity and reports `None` for one that does not fit, never the cost it would have at a larger capacity. With `None` for the inputs both comparators count without values. |
| `candidate_orders`, `StatementOrder`, `BoxOrder`, `BoxSequence`, `box_sides`, `box_spans`, `box_supplies`, `makes_once` | Which orders does a strategy try? | Statement order with release, then retention, then clipped boxes with stored or locally supplied operands, then sequences boxing several statements. A repeated supply requires that particular intermediate's permission. Each `trace(program)` gives a fresh trace. [Family and tie order](#candidate-orders). |
| `symbolic_graph`, `SymbolicGraph` | Which tensor does each statement read through which access? | The dependence edges of a declaration, access by access, with tensors as vertices and one self-edge per accumulator. `consumers` lists the statements that read a tensor as an operand. |
| `recompute_x_in_box`, `store_x_then_tile_u`, `recompute_h_in_place`, `recompute_h_after_split`, `candidate_schedules` | What do the hand schedules of the published declarations cost? | Orders written for the declaration that `mttkrp` or `fusion` builds, and rejected on any other. A box narrower than all rows makes `x` again: the default rule or one permitting `x` accepts it, `False` does not. Of fusion's schedules, one repeats the steps of a single `h` with its operands resident, and the other makes every `h` again just before its consumer after a split, which costs more than storing it. `store_x_then_tile_u` is the family's `BoxOrder("u", {"i": rows, "l": columns}, lines={"x": "j"})`, its stored box with `x` made in lines, trace for trace. `candidate_schedules` names the family that `python -m deinsum mttkrp` compares, each as `((kind, label), trace)` with kind `reuse` or `recompute`, the strategy that decides the rule the trace needs. It is what was tried, not an optimum. |
| `best_feasible_candidate_by_replay` | Which supplied feasible candidate moves the fewest words under a recomputation rule? | Finite family only. Both comparators snapshot the rule before reading any candidate. The order is `Replay.cost`: lower traffic, then lower peak, then fewer updates, then the first supplied candidate. |
| `least_cost` | Which measured candidate wins? | The one ranking the comparators and a report share: `Replay.cost`, then supplied order. Give it `(label, replay)` pairs. |
| `analyze_io`, `Report` | What must every schedule pay, and what does one candidate pay? | The symbolic report binds the program, capacity and rule without enumerating scalar updates. `certificate.claimed` names the winning proof, `groups` explain the counts, and `soap_reference` gives the continuous comparison. Request `candidate()` for a measured order or a structured failure. [Worked example](#analyze-a-declaration). |
| `min_capacity_at_compulsory_traffic` | What is the smallest capacity permitting just the required reads and final stores? | Exact for tiny instances under `False`, where every point runs once: caches equivalent completed-update sets and returns a witness. The threshold is the same under the default rule when `each_intermediate_feeds_one_consumer` holds: each intermediate word feeds at most one distinct update, even if it fills both operand slots. At compulsory traffic the pass supplying that update suffices. Where several updates read a word, recomputation can lower the threshold. A least traffic at another capacity need not carry over. |
| `peak_histogram` | How many complete orders have each first-to-last-use peak? | Explicit tiny enumeration of compute-once orders, for comparison; impractical even for the MTTKRP example. |

Inspect `program.points`, `program.words`, `program.sources` and `dependency_excerpt` to relate a schedule to its declaration, `program.updates_in_place` for the arrays a statement updates in place and `program.uses_of` and `program.readers_of` for how many prescribed operand slots read an address, in all and per statement, the reads each in-place update waits for being those of the statements declared before it, `program.intermediates` for the tensors a rule may permit, `program.compulsory` for the compulsory floor in words, which counts addresses rather than arrays: each input address that some read names before any update overwrites it is charged one read, an assignment overwriting unread, and each address of a final output that some update writes one store, so an array read in part, an input an assignment overwrites or an in-place output with unwritten addresses is charged only for the addresses involved, intermediates for nothing, and a program whose arrays are read and written whole pays the sizes of its inputs and outputs; `program.total_words` for the capacity that admits any legal trace, and `program.update_with_most_words` to name an update that needs as many distinct words as any other, without visiting the domain. For a full custom declaration, candidate comparison and below-threshold witness, see the [MTTKRP walkthrough](.scratch/specs/04-mttkrp.md#reproduce-and-adapt).

## Analyze a declaration

The same declaration supplies the access-annotated symbolic dependence graph, tensor extents, ordered reductions and final outputs. For example, compute `h = A v`, then `score = h · w`:

```python
from deinsum import Access, Program, Statement, analyze_io, replay

program = Program(
    {"i": 2, "k": 3},
    [
        Statement(Access("A", "ik"), Access("v", "k"), Access("h", "i"), reduction="k"),
        Statement(Access("h", "i"), Access("w", "i"), Access("score", ""), reduction="i"),
    ],
    outputs=("score",),
)

capacity = 5
rule = {"h": True}  # only this intermediate may be recomputed
report = analyze_io(program, capacity=capacity, recomputation=rule)
for group in report.groups:
    print(group.statements, group.projections, group.explanation, group.tile)

chosen = report.candidate()  # a Candidate, a NoFit or an Infeasible
assert chosen.order.label == "h in boxes of i by 2"  # the statement orders' 16 transfers in four words

data = {"A": [[1, 2, 3], [4, 0, 1]], "v": [2, -1, 1], "w": [-1, 2]}
run = replay(program, data, capacity=capacity, trace=report.candidate_trace(), recomputation=report.recomputation)
assert run.outputs == {"score": 15}
assert run.peak == chosen.counted.peak == 4
assert 12 <= report.lower_bound <= run.traffic  # 11 input reads and one final store are compulsory
assert run.traffic == chosen.counted.traffic == 16
```

`report.recomputation` snapshots the same rule `replay` accepts. Here the floor of 12 wins: neither statement nor their group gives a stronger count valid for every permitted trace. The selected order costs 16. The gap says nothing about whether a different legal order could do better.

### Reading the certificate

`report.lower_bound` takes the maximum of compulsory traffic and the applicable phase counts. `certificate.groups` covers each statement alone and each connected set of statements. Within a group, sum the members' work caps at one budget under each combination of certified covers. Across groups, take the maximum: a transfer can serve several groups.

Read `Group.explanation` under the report's rule. For each count it compares the raw `term` with the compulsory floor. `value` is the larger of the two, within that count's scope. `certificate.explanation` names the selected bound and the rule it covers. For example, at `3⁴, S=8` MTTKRP's conditional term is 60, but the strongest term covering every trace under the default rule is 28. The report claims the floor of 54.

For a final output reading a direct input and a reduction-free product of two inputs, `mixed` counts local and incoming products separately. Each class gets the whole projection budget. `phase_local` requires **every** consumed product to be made in its consumer's counting phase at that specific budget. The report never promotes that condition to an unconditional claim. `GroupCertificate.claim` filters by the names permitted to repeat.

At `8⁴, S=8` the MTTKRP mixed proof gives 1,551 transfers; making each `x` once gives 2,498. The continuous fused `soap_reference` gives 3,072. Its `required_data` lists each operand and result of a single statement or each distinct external access of a fused group. `recorded_data` follows the pinned simplification, and `beyond` names what the pass may state where the declaration cannot settle it. Two reads of the same tensor can contribute two terms to `required_data` while the proof charges the union of their addresses once. A certified exponent need not give an attaining tile: `inner_tile` can be `None`. See the [upstream comparison](repro/upstream-soap/test_reference.py).

### Candidate orders

`reuse` runs under the strict rule; its hypotheses name the relevant intermediates made once. When repeats are permitted, `recompute` runs under the report's rule. The order of `candidate_orders` breaks ties:

1. Try statement order with release between statements, then retention. Requesting `report.fallback` counts just the first order.
2. Visit reducing statements with free axes in declaration order. On each free axis try sides 1 through 4 and the reference side and its two neighbours, in range and sorted. A reference side is the floor of the upper endpoint of its enclosure, clipped to `[1, extent]`. Clip the last box at each edge. Stored boxes use the member's reference. For each shape, try the producer whole and in lines along each free axis if it has several. Try locally supplying each intermediate read only by this statement, adding sides near the pair's fused tile. `box_spans` offers one-step retention or first-to-last touch where applicable.
3. A pair's `Group.tile` can also cut a reduction into consecutive blocks. Rank only reduction axes by the upper endpoints of their side enclosures at the requested capacity, before clipping and with ties in declared order. The largest streams in the SOAP reference. For execution, clip the second side and try it if it gives a partial block wider than one. A full side still gives one block per outer index tuple: with reduction `jk`, all of `k` in each `j` is `j` by one. Skip this alternative if it gives only one block. Offer a distinct partition once without span variants, alongside the uncut boxes. Make each supplied word once per block before its first read in either operand. `makes_once` checks every split axis against every supply read. See [streaming dimension](GLOSSARY.md#boxes-slabs-and-recomputing) for how the pinned estimator differs.
4. For each connected group of several statements that all reduce and have free axes, try all combinations of plain member boxes (`BoxSequence`). Nonmembers run whole in their declared positions.

`candidate()` ranks fitting orders by transfers, peak, executed updates, then family order. `candidate_trace()` makes a fresh trace or raises `ValueError` naming the failure. `NoFit` lists each order's `Miss` with peak evidence only. `Infeasible` exhibits an update whose distinct words cannot coexist. The family has limits: for MTTKRP at `2⁴`, under either rule, it moves 24 words at capacity ten against an independent optimum of 21. At eleven both costs are 20.

## Milestones

| Milestone | Work in order |
|---|---|
| [06 — Reproduce upstream SOAP](.scratch/specs/06-upstream-soap.md) | Closed with [verified remote records](.scratch/tickets/06-upstream-soap/04-close-remote-evidence.md) for GEMM, fusion and MTTKRP. |
| [07 — Selective recomputation](.scratch/specs/07-recomputation.md) | Closed with replayed witnesses for [product projections](.scratch/tickets/07-recomputation/04-product-projections.md), [protected operand uses](.scratch/tickets/07-recomputation/05-operand-uses.md) and [rule snapshots](.scratch/tickets/07-recomputation/06-rule-snapshot.md). |
| [08 — Implement `analyze_io`](.scratch/specs/08-analyze-io.md) | Closed with [shared-product proofs, ordered boxes and replay comparisons](.scratch/tickets/08-analyze-io/04-shared-products.md#verification). Reproduce [note 5](papers/notes/certified-covers.pdf) with `python papers/notes/strongest_budget.py --all`. |
| [09 — Analysis and dense RI](.scratch/specs/09-analysis-and-ri.md) | Corrected the [streaming axis](.scratch/tickets/09-analysis-and-ri/01-streaming-axis.md#verification) and [proof records](.scratch/tickets/09-analysis-and-ri/02-proof-controls.md), then [froze the sequential controls](.scratch/tickets/09-analysis-and-ri/03-baseline.md). `python papers/notes/sequential_controls.py` derives them again and names any quantity that moved, then [shared the RI cases](.scratch/tickets/09-analysis-and-ri/04-benchmark.md#second-review) and [checked the dense reference](.scratch/tickets/09-analysis-and-ri/05-reference.md#expected-outputs). The RI sequences are [parked](.scratch/plans/soap-engine.md#parked). Next: the [SOAP engine plan](.scratch/plans/soap-engine.md), fundamentals first, opening with the upstream captures of 2MM, the §II chain and RI-TK. See the [handoff](.scratch/HANDOFF.md#queue). |

The [09–20 roadmap](.scratch/plans/09-20.md) makes SOAP the primary analysis
method and pinned DaCe/Deinsum the reference for design comparisons; from
2026-12-26 the [SOAP engine plan](.scratch/plans/soap-engine.md) sets the
order: the RI program, in variations chosen later, is what the engine is for,
and 2MM and RI-TK are its first controls. The later benchmarks are [one dense RI-TJK iteration](.scratch/specs/09-analysis-and-ri.md#benchmark-contract)
with `J − K` observable on [shared, versioned cases](benchmarks/ri/README.md),
and [a tight parallel MTTKRP case](.scratch/specs/12-schedules.md#first-parallel-contract)
with independent virtual-rank replay.

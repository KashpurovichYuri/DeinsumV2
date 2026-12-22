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

Order each access's labels by tensor dimension. Each label selects a statement iteration coordinate; accesses to the same tensor must agree on its ordered shape. For example, `A[i,k]` and `A[k,j]` can read one square matrix. Give each statement its reduction axes in the required order. Inputs and outputs use the tensor's declared dimension order. A scalar has shape `()` and is returned as a number.

```python
from deinsum import Access, Program, Statement, replay, schedule_in_statement_order

dot = Statement(Access("left", "r"), Access("right", "r"), Access("answer", ""), "r")
program = Program({"r": 2}, [dot], outputs=("answer",))
schedule = schedule_in_statement_order(program)
run = replay(program, {"left": [2, -3], "right": [4, 5]}, capacity=3, trace=schedule)
assert run.outputs == {"answer": -7}
assert (run.reads, run.writes, run.peak) == (4, 1, 3)
```

Use `gemm`, `fusion` or `mttkrp` to obtain the published declarations. Each returns the same `Program` as above.

| Operation | Question answered | Scope |
|---|---|---|
| `replay` | Is this trace legal under a recomputation rule, and what does it transfer and execute? | Checks one explicit trace. `True` (the default) lets intermediates be discarded and made again, `False` computes every point once, and a mapping permits only the intermediates it maps to `True`. Final outputs are always computed once. Returns outputs, reads, writes, peak and executed updates. Pass `None` for the inputs to check legality and count without values; `outputs` is then `None`. `resident_at_peak` and `peak_at` name the words resident when the peak was first reached and the operation that reached them. |
| `three_projection_bound` | Do the two operands and the result of a chosen statement cover each index at least twice? | If so, and the tensors are distinct, their three projections give a phase bound at a stated budget, `3S` by default. It counts every creation of an intermediate among them, so it covers every trace under `False` and, under permission, only the traces that make that intermediate once. This checks one proof; [the upstream SOAP milestone](.scratch/specs/06-upstream-soap.md) addresses selection of projections and statement groups. |
| `WorkCap`, `uncovered_axes` | How much work can a tile do on a budget of `X` words? | A **cover** weights the projections of a domain so that every axis carries total weight at least one. Its cap `∏(w·X/α)^w` is floored in exact integer arithmetic, and `αS/(α−1)` is the budget of least intensity. In floating point the fused MTTKRP cap floors to 15 at `X=20`; exactly, it is 16. |
| `optimal_cover`, `cover_family`, `Cover.certify`, `tensor_weights`, `tile_constants`, `cover_proposer`, `VertexProposer`, `HighsProposer` | Which cover bounds a statement's work, and who proposed it? | The incidence of the statement's accesses goes to a **cover proposer**: the default enumerates the vertices of the cover problem and its dual exactly, and an adapter to SciPy's HiGHS sits behind the optional extra `solver` (`python -m pip install 'deinsum[solver]'`). The package admits a pair of weights and tile lengths only through the exact check `Eᵀw ≥ h`, `Ee ≤ 1`, `Σw = hᵀe` in rationals, refuses a pair that fails and never repairs it; the certificate names the proposer. Weights are summed by tensor over the union of its charged addresses, so the matrix square's three half weights become `(1, 1/2)` on `(A, C)`. The exponent is not the constant: among covers of one weight the most spread is tightest, `X²/16` against `X²/4` on the four-term control. `cover_family` adds the equal half weights when they cover, since at a small budget a looser cover can give the smaller work cap. |
| `phase_bound`, `phase_bounds`, `cover_counts` | Which lower bounds does a declaration support at one capacity, and which traces does each cover? | A counting phase has at most `X−S` marks. Each `PhaseBound` names its scope and uses a stated budget or the strongest integer budget, found without a scan: an envelope bounds every later count once it has begun to fall, caps that are all linear have a closed form, and `Stop` names the rule, the budgets evaluated and the enclosure that ended the search; the full scan stays the tests' oracle. `cover_counts` evaluates every certified cover of a statement, the strongest first, and charges the creation of an intermediate artificially, which holds exactly when it is made once. For a final output consuming a product of two inputs with no declared reduction axes, `phase_bounds` maps its factors into the consumer's coordinates and checks the cover there. It sums weights on shared tensors so each address is budgeted once. If the factor cover fails, only the applicable three-projection count remains. [Proof and replayed examples](.scratch/tickets/07-recomputation/04-product-projections.md). |
| `phase_local_holds` | Does this trace meet the premise of the conditional bound at this budget? | Cuts the trace by the same marks and reports whether every consumed product was made in its consumer's phase; it refuses a statement that has no conditional count. It reads moves and updates; only `replay` checks that the trace is legal. |
| `schedule_in_statement_order`, `emit_moves_for_grouped_updates` | Which memory moves implement this order? | Constructs a witness to try. The emitter takes a complete legal order split into **groups**: a word stays resident from its first to its last touch in its group, narrowed by `hold`, a **span** of axes per tensor. At a split, the `recomputation` rule decides whether an intermediate that a later group only defines again is stored. Pass the trace to `replay` to check dependencies, numerical outputs, capacity and traffic. |
| `box_updates` | Which updates of one statement lie in a clipped box of its free axes? | An order, visited reduction step by reduction step in the declared order, so every output word gets its steps in order wherever the box lies. It emits no moves: give it to the emitter as one group. |
| `replay_candidates` | What does each named candidate cost at one capacity? | Replays every candidate at that capacity and reports `None` for one that does not fit, never the cost it would have at a larger capacity. With `None` for the inputs both comparators count without values. |
| `candidate_orders`, `StatementOrder`, `BoxOrder`, `BoxSequence`, `box_sides`, `box_spans`, `box_supplies`, `makes_once` | Which orders does a strategy try, in what order? | Both strategies start from statement order with release between statements, then statement order retaining intermediates; then each statement with a reduction is visited box by box, with sides one to four on each free axis near the reference tile (`box_sides`), each box stored, whole and with the statement of each intermediate it alone reads run in lines before it (`BoxOrder.lines`, one order per free axis of a statement with several), and then making that intermediate again under every span variant (`box_spans`): an input whose uses straddle steps is held for one step or from first to last touch, and the empty span narrows nothing. A line holds only its own words, one update's for a product or one output row's for a statement with a reduction, where the whole statement holds all it reads across, and it loads again an input that other lines read. A box that repeats nothing, lined or not, belongs to both strategies (`makes_once`); one that makes its intermediate again only to `recompute`. Last, each connected group of statements whose every member reduces is visited by a sequence of plain boxes, one per member in declaration order (`BoxSequence`), with every combination of the members' sides: each member's boxes are emitter groups, the earlier statement's before the later's, so the order fits where neither whole statement does and repeats nothing. A tie between candidates goes to the earlier order, and a winner is best in the supplied family. An order makes a fresh trace on each `trace(program)` call, so one candidate can be measured and later replayed. |
| `symbolic_graph`, `SymbolicGraph` | Which tensor does each statement read through which access? | The dependence edges of a declaration, access by access, with tensors as vertices and one self-edge per accumulator. `consumers` lists the statements that read a tensor as an operand. |
| `recompute_x_in_box`, `store_x_then_tile_u`, `recompute_h_in_place`, `recompute_h_after_split`, `candidate_schedules` | What do the hand schedules of the published declarations cost? | Orders written for the declaration that `mttkrp` or `fusion` builds, and rejected on any other. A box narrower than all rows makes `x` again: the default rule or one permitting `x` accepts it, `False` does not. Of fusion's schedules, one repeats the steps of a single `h` with its operands resident, and the other makes every `h` again just before its consumer after a split, which costs more than storing it. `store_x_then_tile_u` is the family's `BoxOrder("u", {"i": rows, "l": columns}, lines={"x": "j"})`, its stored box with `x` made in lines, trace for trace. `candidate_schedules` names the family that `python -m deinsum mttkrp` compares, each as `((kind, label), trace)` with kind `reuse` or `recompute`, the strategy that decides the rule the trace needs. It is what was tried, not an optimum. |
| `best_feasible_candidate_by_replay` | Which supplied feasible candidate moves the fewest words under a recomputation rule? | Finite family only. Both comparators snapshot the rule before reading any candidate. The order is `Replay.cost`: lower traffic, then lower peak, then fewer updates, then the first supplied candidate. |
| `least_cost` | Which measured candidate wins? | The one ranking the comparators and a report share: `Replay.cost`, then supplied order. Give it `(label, replay)` pairs. |
| `analyze_io`, `Report` | What must every schedule pay at this capacity, and what does one candidate pay? | Binds the declaration, the capacity and a snapshot of the rule; deriving the report enumerates nothing. `lower_bound` is the compulsory floor or the strongest capacity term that holds for every trace under the rule, whichever is larger; `certificate.claimed` names which, the explanation names the regime and the groups considered, and `certificate.groups` hold each candidate group's counts under each combination of its members' certified covers, and a consumer of a product its `mixed` count, which needs no premise, beside `phase_local`, a conditional count that is carried and never claimed; a certificate's `claim` names the strongest count a rule may claim. Each statement alone and each connected set of statements is a candidate group (`candidate_groups`); `groups` explain them, saying which projected words are inputs, created inside, incoming or a final output, beside `soap_reference`, the continuous reference a pinned upstream record maps onto field for field (`budget`, `lengths`, `inner_tile`, `intensity`, `leading_term`), whose `required_data` counts every projection outside the group and whose `recorded_data` is the same data as the pinned code's simplification keeps it where the declaration settles what the pinned pass would sum, and otherwise says what the pass may state: the entries one per array and access, the output of a reducing member counted and of a reduction-free one dropped, then the terms of low degree dropped under SymPy's order of the axis names. A group of several statements takes the reference of the fused statement and a count under the sum of its members' caps at one budget (`group_counts`; a tighter cap would share the budget between the members at the price of a share fixed in advance, which no control needs); `Group.tile` is the integer box nearest the reference of a group of one statement. `fallback` is the fallback order's own replay at the capacity. `candidate(strategy=None)` counts the generated orders without values, once per strategy, and returns a `Candidate`, the best in the supplied family, a `NoFit` (one `Miss` per order with the words resident at its peak) or an `Infeasible` (a prescribed update and its distinct words). `candidate_trace()` returns a fresh trace of the selection, or raises `ValueError` naming the outcome. `strategies` lists `reuse` always and `recompute` when the rule permits some intermediate; reuse orders are counted under `False`, so each strategy's `certificate` is read under the rule its orders are counted under: the report's own for `recompute`, the strict rule for `reuse`, whose `hypotheses` state the made-once premise that carries its bound to the report's rule. A `solver` argument names the cover proposer. |
| `min_capacity_at_compulsory_traffic` | What is the smallest capacity permitting just the required reads and final stores? | Exact for tiny instances under `False`, where every point runs once: caches equivalent completed-update sets and returns a witness. The threshold is the same under the default rule when `each_intermediate_feeds_one_consumer` holds: each intermediate word feeds at most one distinct update, even if it fills both operand slots. At compulsory traffic the pass supplying that update suffices. Where several updates read a word, recomputation can lower the threshold. A least traffic at another capacity need not carry over. |
| `peak_histogram` | How many complete orders have each first-to-last-use peak? | Explicit tiny enumeration of compute-once orders, for comparison; impractical even for the MTTKRP example. |

Inspect `program.points`, `program.words`, `program.sources` and `dependency_excerpt` to relate a schedule to its declaration, `program.intermediates` for the tensors a rule may permit, `program.total_words` for the capacity that admits any legal trace, and `program.widest_update` to name an update that needs as many distinct words as any other, without visiting the domain. For a full custom declaration, candidate comparison and below-threshold witness, see the [MTTKRP walkthrough](.scratch/specs/04-mttkrp.md#reproduce-and-adapt).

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

The caller supplies neither a proof nor a tiler. The report binds a recomputation rule as well as a capacity, the same rule `replay` accepts: the default permits intermediate recomputation, `False` protects all tensors, and a mapping permits only explicitly enabled intermediates; `report.recomputation` is that snapshot in a form `replay` accepts. The report claims the compulsory floor or the strongest capacity term that holds for every trace under the rule, whichever is larger, and explains why: here both statements' least-weight covers have exponent one, so the floor is claimed. `candidate()` counts the generated orders without values, once per strategy, and `candidate_trace()` makes a fresh trace of the selection for the independent numerical replay; the selection is best in the supplied family, not a proof that no cheaper legal trace exists. A miss names the words resident at its peak; only an update whose own distinct words exceed the capacity proves a program infeasible. A continuous SOAP reference, a finite lower bound for every legal order, and the best replayed candidate in a finite family answer different questions.

| Milestone | Work in order |
|---|---|
| [06 — Reproduce upstream SOAP](.scratch/specs/06-upstream-soap.md) | Closed with [verified remote records](.scratch/tickets/06-upstream-soap/04-close-remote-evidence.md) for GEMM, fusion and MTTKRP. |
| [07 — Selective recomputation](.scratch/specs/07-recomputation.md) | Closed with replayed witnesses for [product projections](.scratch/tickets/07-recomputation/04-product-projections.md), [protected operand uses](.scratch/tickets/07-recomputation/05-operand-uses.md) and [rule snapshots](.scratch/tickets/07-recomputation/06-rule-snapshot.md). |
| [08 — Implement `analyze_io`](.scratch/specs/08-analyze-io.md) | In progress: [report and fallback](.scratch/tickets/08-analyze-io/01-report-and-fallback.md), [single-statement proof and tile](.scratch/tickets/08-analyze-io/02-projections-and-tile.md) and [statement groups](.scratch/tickets/08-analyze-io/03-statement-groups.md) closed with their reviews, giving the compulsory floor or the strongest certified capacity term, counted for each statement alone and for each connected set of statements and combined by maximum, the continuous reference, and box orders that replay. Next: [shared products](.scratch/tickets/08-analyze-io/04-shared-products.md). See the [handoff](.scratch/HANDOFF.md#queue). |

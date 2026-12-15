# Analyze a declared program and replay a candidate at the same capacity

**Status:** approved; revisit its tickets at the review of [07 — Recomputation](07-recomputation.md), whose measured schedules may change them. Implementation follows closure of [06 — Upstream SOAP](06-upstream-soap.md). **Tickets:** [01 — Report and fallback](../tickets/08-analyze-io/01-report-and-fallback.md) · [02 — Derive a phase bound and tile](../tickets/08-analyze-io/02-projections-and-tile.md) · [03 — Compare statement groups](../tickets/08-analyze-io/03-statement-groups.md) · [04 — Account for shared products](../tickets/08-analyze-io/04-shared-products.md).

## Problem statement

A researcher can declare a new contraction today but must choose a proof, statement, and tiler to compare a bound with a feasible cost. Those choices require precisely the analysis the program should perform.

## Solution and user stories

1. As a researcher, I supply any supported dense, ordered `Program` and fast-memory capacity in scalar words. I get a lower bound on reads plus writes over **all legal interleavings** of that program. No numerical inputs, second graph, kernel name, projection count, phase budget or tile width are required.
2. As a reader, I can see which statements were grouped, which accesses limit work per phase, and how the analysis accounts for produced values and final stores. If only compulsory traffic is justified, the report gives that floor and explains why.
3. As a schedule author, I can request an executable candidate for the same program and capacity and pass it to independent replay. I can distinguish a proposed tile, the actual schedule used, and its measured traffic.
4. As a researcher comparing rules, I can protect one intermediate, allow another to be recomputed, and see which claim or candidate changes without changing the declaration.
5. As a reader comparing with DaCe/Deinsum, I can inspect the continuous reference next to a finite certificate and a replayed cost, including when a reference tile cannot respect the ordered reduction.

## Public interface

| Operation or result | Contract |
|---|---|
| `report = analyze_io(program, capacity=S, recomputation=True)` | Bind the program, capacity and a snapshot of [the same rule as replay](07-recomputation.md#execution-rule). Use its extents, ordered reductions, accesses and required outputs. Derive the symbolic dependence graph (SDG) from its access-annotated edges, including accumulator self-edges. Do not enumerate scalar updates or allocate numerical tensors to answer the symbolic query. |
| `report.lower_bound` | An integer lower bound on **total physical transfers** for the whole program at `S` over every execution permitted by the report's recomputation rule, at least its compulsory traffic. A bound conditional on executing a particular grouping is not a bound for every order. |
| `report.groups` | Each selected group identifies its declared `statements`, the `projections` used in its proof, an `explanation` of the budget and its assumptions, and a proposed `tile` if one was derived. Explain a compulsory-only result and identify a fallback schedule as such. Tile dimensions refer to declared axes; a phase budget is not simultaneous fast storage. |
| `report.strategies` | Describe the `reuse` strategy under every rule, and `recompute` when at least one intermediate is permitted to repeat. Each identifies its supported orders, its bound and any extra proof hypotheses, and carries a certificate of the same shape as `report.certificate` with those hypotheses marked conditional. An enabled strategy need not improve traffic, fit, or have a stronger bound. A trace using both local and incoming products is legal. |
| `report.soap_reference` | Where available, identify group, required-data/work expressions, intensity, continuous budget, tile and leading traffic term. The package always derives it from the declaration and reads no reproduction record; agreement with an observed upstream reply is checked by the reproduction's tests. A direct return, a bound with no attaining box, or no reference is meaningful. Never substitute this term for `lower_bound`. |
| `report.certificate` | Plain data sufficient to check the scope and arithmetic of the reported proof: declaration/group, rule, `S`, counted points and supply classes, distinct-address premises, marks and correction to physical traffic, projections, rational weights, integer `X`, exact floors, last phase, compulsory floor and result. A compulsory-only certificate names its required inputs and final outputs and explains the fallback. |
| `report.candidate_trace(strategy=None)` | Only on request, choose from the documented finite set of candidates allowed by the rule (or of the requested strategy). Count them by running the replay engine without numerical values: least traffic, then least peak, then fewest executed updates, then stable candidate order. On success return a fresh iterable of `Point` and `Move`; identify the actual integer box/order and measured cost separately from the reference. On failure distinguish **no fitting candidate generated** (identify limiting update and words when known) from **proved infeasible** (a required update's own distinct words cannot coexist). An invalid trace is not a no-fit result. |
| `replay(program, inputs, capacity=S, trace=…, recomputation=…)` | Independently check the chosen trace at the report's capacity and rule; return outputs, reads, writes, peak and executed updates. Expose the report's effective rule in a form usable by replay. Only numerical replay needs user data. An attainable cost bounds the minimum from above. |

The [planned usage example](../../README.md#planned-automatic-io-analysis) shows the whole interaction. No caller-supplied SDG or new trace format is needed.

## Implementation decisions

- Start from the candidate-group comparisons and solver expressions **observed** in milestone 06. Use the SDG for producer–consumer relationships and the declaration for iteration domains, ordered tensor axes, reduction order and outputs. A scalar DAG excerpt serves a different query.
- Derive the projections and weights for the selected work; justify which distinct words can be charged to a phase **before** using its budget. Account for repeated accesses to the same storage, incoming intermediates, free creations, and the final short phase. Combine whole-program lower bounds by maximum; summing group costs needs a proof that transfers are not charged twice.
- Derive candidate loop extents from the declared maps. Clip tiles at domain edges and account for operands and the distinct accumulator at the actual capacity. Use a proven special case based on structural assumptions when appropriate. The historical bounds and hand schedules remain independent comparisons; recognizing tensor names or dispatching to a named kernel does not satisfy this interface.
- Keep rule normalization in one place. Inspect the permission on the **specific** product used by a proof; allowing repeats elsewhere does not invalidate a compute-once argument about that word. A permission, a construction strategy, and a checked phase-locality hypothesis answer different questions.
- Keep order selection separate from move emission. Try statement order with release between statements, immediate consumption, and legal clipped integer boxes near the continuous reference when available. Specify rounding, clipping, traversal and the finite parameter set so that someone else can reproduce the comparison. At explicit group splits save versions needed for later reads, not values about to be remade. No arbitrary eviction search within a group.
- Select on demand by counts that the replay engine produces without numerical values. One implementation of legality and counting serves `replay` and this selection; the generator adds no checker of its own and certifies neither dependencies nor costs. Preserve the normalized rule when checking a candidate; `reuse` must also pass strict replay. Show the selected working box and its traffic even if rounding or ordering produces a different shape from the reference.

## Testing decisions

- Start with the README's unfamiliar two-statement weighted sum. At `S=5`, replay must return `score=15`, `peak <= 5`, and `12 <= lower_bound <= traffic` (eleven distinct input words, one final store). Exercise the same interaction after renaming tensors or permuting axes with their data.
- For a dot product, a cover exponent of one does not give a finite continuous optimum via the formula for exponents greater than one. Also exercise two operand accesses to the same tensor: count distinct addresses, or explain why only the compulsory bound is justified.
- Use the [three published examples](../../README.md#run-the-examples) as independent controls. Recover the GEMM phase proof without passing its name; compare grouped fusion against its six-word witness; check MTTKRP against both phase accounting and the ten- and eleven-word witnesses. Compare lower bounds and replay at the **same capacity**. Keep the existing independent counts; a successful replay does not validate a phase proof.
- For a large symbolic-only query, ensure the report does not call scalar point/trace enumeration. For small inputs, request the winning trace twice and replay it; check the same costs and outputs. Exercise miss vs infeasibility, mutated caller mappings, and a strict/permissive comparison under identical extents and capacity.

## Out of scope

Changing the contraction path, reassociating reductions, a globally optimal spill search, eviction inside a group, new chemistry programs, and distributed execution. The symbolic result is for the supported ordered declaration language; neither an exact finite minimum nor a useful tile is guaranteed for every declaration.

**Future:** the certificate should let a separate Lean checker verify the cover instance, floors and phase arithmetic while treating the charge lemma as an explicit hypothesis. Joint budgeting for local/incoming consumers, upstream MATLAB comparison when available, and a compute/transfer cost model remain separate questions. Dense RI-TJ (transformed integrals, Eq. 9) is the first chemistry target after these fundamentals.

# Analyze a declared program and replay a candidate at the same capacity

**Status:** interface agreed; implementation blocked on the [upstream reproductions](06-upstream-soap.md). **Tickets:** [01 — Report and fallback](../tickets/07-analyze-io/01-report-and-fallback.md) · [02 — Derive a phase bound and tile](../tickets/07-analyze-io/02-projections-and-tile.md) · [03 — Compare statement groups](../tickets/07-analyze-io/03-statement-groups.md) · [04 — Account for shared products](../tickets/07-analyze-io/04-shared-products.md).

## Problem statement

A researcher can declare a new contraction today but must choose a proof, statement, and tiler to compare a bound with a feasible cost. Those choices require precisely the analysis the program should perform.

## Solution and user stories

1. As a researcher, I supply any supported dense, ordered `Program` and fast-memory capacity in scalar words. I get a lower bound on reads plus writes over **all legal interleavings** of that program. No numerical inputs, second graph, kernel name, projection count, phase budget or tile width are required.
2. As a reader, I can see which statements were grouped, which accesses limit work per phase, and how the analysis accounts for produced values and final stores. If only compulsory traffic is justified, the report gives that floor and explains why.
3. As a schedule author, I can request an executable candidate for the same program and capacity and pass it to independent replay. I can distinguish a proposed tile, the actual schedule used, and its measured traffic.

## Public interface

| Operation or result | Contract |
|---|---|
| `report = analyze_io(program, capacity=S)` | Use the extents, ordered reductions, accesses and required outputs already in `Program`. Derive the symbolic dependence graph (SDG) from its access-annotated edges, including accumulator self-edges. Do not enumerate scalar updates to answer the symbolic query. |
| `report.lower_bound` | An integer lower bound on **total physical transfers** for the whole program at `S`, at least its compulsory traffic. A bound conditional on executing a particular grouping is not a bound for every order. |
| `report.groups` | Each selected group identifies its declared `statements`, the `projections` used in its proof, an `explanation` of the budget and its assumptions, and a proposed `tile` if one was derived. Explain a compulsory-only result and identify a fallback schedule as such. Tile dimensions refer to declared axes; a phase budget is not simultaneous fast storage. |
| `report.candidate_trace()` | On request, return a fresh iterable of the existing `Point` and `Move` objects, or report that no fitting candidate was derived. A returned candidate respects reduction order, produces and stores the required outputs, and fits in `S`. If no suitable tile was derived, visit updates in legal order and release live words at statement boundaries, storing those needed later. Report no candidate separately from infeasibility. If a required update's distinct words cannot coexist, report infeasibility rather than returning an invalid candidate. |
| `replay(program, inputs, capacity=S, trace=report.candidate_trace())` | Existing interface: check the trace independently and return outputs, reads, writes and peak. Only this step needs numerical data. An attainable cost is an upper bound; it need not equal `report.lower_bound`. |

The [planned usage example](../../README.md#planned-automatic-io-analysis) shows the whole interaction. No caller-supplied SDG or new trace format is needed.

## Implementation decisions

- Start from the candidate-group comparisons and solver expressions **observed** in milestone 06. Use the SDG for producer–consumer relationships and the declaration for iteration domains, ordered tensor axes, reduction order and outputs. A scalar DAG excerpt serves a different query.
- Derive the projections and weights for the selected work; justify which distinct words can be charged to a phase **before** using its budget. Account for repeated accesses to the same storage, incoming intermediates, free creations, and the final short phase. Combine whole-program lower bounds by maximum; summing group costs needs a proof that transfers are not charged twice.
- Derive candidate loop extents from the declared maps. Clip tiles at domain edges and account for operands and the distinct accumulator at the actual capacity. Use a proven special case based on structural assumptions when appropriate. The historical bounds and hand schedules remain independent comparisons; recognizing tensor names or dispatching to a named kernel does not satisfy this interface.

## Testing decisions

- Start with the README's unfamiliar two-statement weighted sum. At `S=5`, replay must return `score=15`, `peak <= 5`, and `12 <= lower_bound <= traffic` (eleven distinct input words, one final store). Exercise the same interaction after renaming tensors or permuting axes with their data.
- For a dot product, a cover exponent of one does not give a finite continuous optimum via the formula for exponents greater than one. Also exercise two operand accesses to the same tensor: count distinct addresses, or explain why only the compulsory bound is justified.
- Use the [three published examples](../../README.md#run-the-examples) as independent controls. Recover the GEMM phase proof without passing its name; compare grouped fusion against its six-word witness; check MTTKRP against both phase accounting and the ten- and eleven-word witnesses. Compare lower bounds and replay at the **same capacity**. Keep the existing independent counts; a successful replay does not validate a phase proof.

## Out of scope

Changing the contraction path, reassociating reductions, a globally optimal spill search, eviction inside a group, new chemistry programs, and distributed execution. The symbolic result is for the supported ordered declaration language; neither an exact finite minimum nor a useful tile is guaranteed for every declaration.

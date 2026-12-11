# Sequential MTTKRP: one product, many consumers

**Tickets:** [Declaration and witnesses](../tickets/04-mttkrp/01-witnesses.md) · [Projection argument and worked note](../tickets/04-mttkrp/02-projections.md)

## Problem statement

Deinsum §IV-E, Fig. 4 groups a Khatri–Rao product with a contraction. In our previous example each intermediate had one consumer. Here a product has one consumer **per row**. We want to see exactly what must stay live and which sense of “optimal” can be established from the declaration.

## Solution

Fix the paper's path: $x_{jk\ell}=v_{j\ell}w_{k\ell}$, then $u_{i\ell}=\sum_{j,k}t_{ijk}x_{jk\ell}$. “Then” orders a consumer after its product is available; it need not wait for the whole tensor. [Research note 3](../../papers/notes/mttkrp.pdf) studies this program in the sequential memory model. Its scalar witnesses and phase proofs use the same arithmetic and final output.

## What is derived, what is scheduled, what is searched?

| Question | Method and source | What this milestone delivers |
|---|---|---|
| What must **every** schedule pay? | **SOAP/Deinsum analysis:** derive domains and accesses, form the symbolic dependence graph, consider statement groupings, then optimize work under an address budget. SOAP Fig. 2, §§4.5, 6; Deinsum §IV-C/E, Fig. 4. | The prototype derives projections and dependencies. The note works the symbolic optimizations and proves two finite sequential bounds by hand. A tile suggested by a relaxation is not yet a feasible trace. |
| What can a particular order achieve? | **Construction and replay:** specify integer loops, group boundaries and which live words stay resident; check moves, peak, ordered dependencies and output. Compare COSMA §§5.2.7–5.3 for GEMM's distinction between the reuse bound and its feasible tile. | Hand-designed MTTKRP schedules. Retaining an intermediate across statements can save the same round trip as consuming it immediately. |
| Which supplied parameter works best at this $S$? | **Finite enumeration and replay:** try every supplied candidate, discard those exceeding capacity and compare actual reads plus writes. | Best width in the rank-slab family. At $S=10$, that is width one at 28 words, although 21 is achievable. The width was not selected by SOAP. |
| How small can $S$ be with **no** extra transfers? | **Tiny exact search:** consider every legal next scalar update, caching equivalent completed-update sets. Independently replay the witness. | A global minimum capacity at $Q_0$ for the tiny instance. The search does not explore eviction/reload choices to minimize $Q$ below threshold. |

The original [Deinsum entry point](https://github.com/spcl/dace/blob/7688e07e522aaeeae91d216bd856d3fcfa2b9a97/dace/transformation/estimator/soap/deinsum.py#L19-L40) constructs the graph and requests its I/O analysis. The [SDG analysis](https://github.com/spcl/dace/blob/7688e07e522aaeeae91d216bd856d3fcfa2b9a97/dace/transformation/estimator/soap/sdg.py#L1280-L1336) enumerates statement subgraphs and compares symbolic costs; [`SoapStatement.solve`](https://github.com/spcl/dace/blob/7688e07e522aaeeae91d216bd856d3fcfa2b9a97/dace/transformation/estimator/soap/soap.py#L132-L160) forms the required-data and work expressions. **Enumerating groupings of statements is different from enumerating orders of scalar updates.** Here the contraction path and reduction orders are supplied, not selected; the paper's parallel communication result is not an exact serial transfer count.

### Implications for the researcher-facing interface

- Use the declaration's tensor and index names. “Compute all $x$, then update $u$” is a caption for this example. The reusable decision is *execute in statement order*, with an independent choice to retain live words or release them between statements. Executing statements in order does not imply writing their intermediate.
- Distinguish proposing an arithmetic order, emitting memory moves for grouped updates, and independently replaying the resulting schedule. [`schedule_in_statement_order`](../../src/deinsum/schedules.py) applies to any declaration; [`reuse_each_x_across_rows`](../../src/deinsum/kernels/mttkrp.py) specifies the rank-block family. `emit_moves_for_grouped_updates` emits moves for supplied groups without optimizing the order.
- State the objective, the search space and the evidence with each result: a symbolic lower bound and its assumptions; a feasible schedule and its measured traffic/peak; the best **supplied** feasible candidate by replay; or the minimum capacity at compulsory traffic over **all** legal scalar orders. Matching a finite lower bound proves a minimum; matching only asymptotic growth proves a scaling result.
- Projection constraints can be formed from access maps; e.g., the consumer's coordinate cover gives exponent $3/2$, and minimizing the resulting upper bound on updates per charged word gives $X=3S$. A proof must also justify which addresses the budget covers, including an intermediate produced without a load. An access map alone does not supply that proof. There is no general automatic tight-bound or schedule generator here.

The [unified-interface spec](05-unified-interface.md) records the subsequent design review.

## User stories

1. As a researcher, I can enter a product without a reduction and a contraction with two ordered reduction axes.
2. As a reader, I can identify every consumer of one product, and distinguish its last use from its first.
3. As a schedule author, I can separate the two statements, retain a product across its consumers, or vary a tile width without changing the arithmetic.
4. As a researcher with a capacity in words, I can select the best feasible parameter in an explicitly specified finite family.
5. As a reviewer, I can replay a tiny globally optimal compulsory-traffic witness independently of the search.
6. As a reader comparing the papers, I can tell which parameters solve a projection problem and which are verified for an executable schedule.

## Implementation decisions

- Positive rectangular extents, inputs \(t,v,w\), only \(u\) a required output. Each \(x\) uses one update of a fresh zero; \(u\) reduces in lexicographic \((j,k)\), with \(k\) faster. In-place accumulators, empty initial fast memory, scalar transfers, no reassociation or recomputation.
- Use the existing program interface. Derive sizes and dependencies; guide the choice of finite schedules with concrete orders. A split between groups releases their words; merely finishing the first statement need not store its result.
- For the finite family, vary the number of consecutive rank columns per group. Minimize replayed reads plus writes under a capacity; distinguish this from minimizing capacity at compulsory traffic over **all** legal interleavings.

## Testing decisions

Compare both schedules to an independent direct contraction on signed data and unequal extents. Check fan-out, order, work, compulsory words, and premature release. At all extents two, compare retained and searched witnesses. For any symbolic parameter, show the objective and constraints and check substitution against the source. Illustrate what can and cannot be inferred about sequential phases.

## Out of scope

Parallel execution, contraction-path selection, a general SOAP solver, exact traffic at every capacity, and RI-TJ.

## How to review the theory

Read the [note](../../papers/notes/mttkrp.pdf) alongside the [glossary](../../GLOSSARY.md):

1. **Page 1 — graph and measured schedules.** Follow one product to both rows. Compare the two statement-order traces: identical arithmetic order, different memory moves. Then check which words cross a rank-slab boundary. Slabs are decisions of this family; phases on pp. 3–4 are accounting intervals in any legal schedule.
2. **Page 2 — threshold and excess traffic.** Check the sufficient capacity $P+N_\ell+1$ against the live products, then separate that construction from the proof of necessity on the tiny instance. At $S=10$ the threshold supplies the lower bound 21; replay below supplies the matching witness. The exact excess at smaller feasible capacities is not established.
3. **Page 3 — Fig. 4 and the first phase proof.** $I,J,K,L$ are block lengths; $N_i,N_j,N_k,N_\ell$ are full extents. At $X=20$ compare the distinct **inputs** of two boxes, then add the output projection to obtain the four-projection relaxation. In an arbitrary phase distinguish products made locally from incoming products; only the former justify counting factor addresses for the consumer.
4. **Page 4 — a second all-schedules proof.** Mark each product creation once, no matter how many times it is reused. Compare **at the same $X=20$**: 1,488 versus 2,368 are lower bounds on the same minimum at all extents eight, $S=8$. Then change to $X=24$ to get 2,464. Check the subtraction of the 512 artificial charges. No schedule at these extents is claimed to attain those counts. The final asymptotic comparison uses a separate, explicit schedule for its upper bound.

## Reproduce and adapt

After [installation](../../README.md#run-the-examples), read [the note](../../papers/notes/mttkrp.pdf) and run `python -m deinsum mttkrp`. To use the same route for your own program, replace the extents, statements and required outputs below. Each access preserves axis order. The last statement argument gives the ordered reduction axes; `""` means one update per result element. Numerical inputs and capacity belong to replay, not the declaration.

```python
from deinsum import (
    Access, Program, Statement, best_feasible_candidate_by_replay, emit_moves_for_grouped_updates,
    min_capacity_at_compulsory_traffic, replay, reuse_each_x_across_rows,
)

p = Program(dict(i=2, j=2, k=2, l=2), (
    Statement(Access("v", "jl"), Access("w", "kl"), Access("x", "jkl"), ""),
    Statement(Access("t", "ijk"), Access("x", "jkl"), Access("u", "il"), "jk"),
), outputs=("u",))
data = {"t": [[[1, 2], [3, 4]], [[-1, 0], [2, 5]]],
        "v": [[2, -1], [3, 4]], "w": [[-2, 1], [5, 2]]}
assert (p.work, p.compulsory) == (24, 20)
tiny = min_capacity_at_compulsory_traffic(p)  # exponential: tiny domains only
run = replay(p, data, tiny.capacity, emit_moves_for_grouped_updates(p, [tiny.order]))
assert (tiny.capacity, run.reads, run.writes) == (11, 16, 4)

# For another program, supply its own family of candidate traces here.
widths = ((b, reuse_each_x_across_rows(p, b)) for b in range(1, p.extents["l"] + 1))
width, run = best_feasible_candidate_by_replay(p, data, 11, widths)
assert (width, run.reads + run.writes) == (1, 28)
```

`best_feasible_candidate_by_replay` returns `None` if no candidate fits. Its optimum is only within the given family. `min_capacity_at_compulsory_traffic` instead considers all legal interleavings at compulsory traffic. Neither call derives tight symbolic I/O bounds or minimizes traffic at every capacity.

**Replay the one-extra-read witness.** Continue the preceding Python example with its `p` and signed `data`. This time the two rank columns are produced for each reduction pair before either row consumes them. Split the lifetime of just one *input*, without a store:

```python
from deinsum import one_extra_read_witness

# Drop w[1,0] after producing x[0,1,0]; load it again for x[1,1,0].
run = replay(p, data, 10, one_extra_read_witness(p))
assert (run.reads, run.writes, run.peak) == (17, 4, 10)
assert run.outputs == {"u": [[58, 39], [67, 49]]}
```

Run `python3 -m unittest -v tests.test_mttkrp` for the independent numerical and schedule checks. Regenerate the figure with `python3 -m papers.notes.mttkrp_figure`, then compile `papers/notes/mttkrp.tex` with `pdflatex` from the root.

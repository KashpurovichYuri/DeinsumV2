# Sequential MTTKRP: one product, many consumers

**Tickets:** [Declaration and witnesses](issues/01-witnesses.md) · [Projection argument and worked note](issues/02-projections.md)

## Problem statement

Deinsum §IV-E, Fig. 4 groups a Khatri–Rao product with a contraction. In our previous example each intermediate had one consumer. Here a product has one consumer **per row**. We want to see exactly what must stay live and which sense of “optimal” can be established from the declaration.

## Solution

Fix the paper's path: \(x_{jk\ell}=v_{j\ell}w_{k\ell}\), then \(u_{i\ell}=\sum_{j,k}t_{ijk}x_{jk\ell}\). Use the existing declaration, graph queries, search and replayer. Give both a finite example and a short illustrated derivation comparing our sequential memory model with the printed projection budget.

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

## Further notes

Use the [program and memory glossary](../../GLOSSARY.md). Capital letters in Deinsum's projection optimization denote block lengths; use \(N_i,N_j,N_k,N_\ell\) for full sizes.

## Reproduce and adapt

Read [the note](../../papers/notes/mttkrp.pdf), then run `python3 -m contractions.mttkrp` at the repository root. To use the same route for your own program, replace the extents, statements and required outputs below. Each access preserves axis order. The last statement argument gives the ordered reduction axes; `""` means one update per result element. Numerical inputs and capacity belong to replay, not the declaration.

```python
from contractions.model import Access, Program, Statement
from contractions.exact import search_threshold
from contractions.schedules import choose_parameter, ordered_trace
from contractions.replay import replay
from contractions.mttkrp import rank_slabs

p = Program(dict(i=2, j=2, k=2, l=2), (
    Statement(Access("v", "jl"), Access("w", "kl"), Access("x", "jkl"), ""),
    Statement(Access("t", "ijk"), Access("x", "jkl"), Access("u", "il"), "jk"),
), outputs=("u",))
data = {"t": [[[1, 2], [3, 4]], [[-1, 0], [2, 5]]],
        "v": [[2, -1], [3, 4]], "w": [[-2, 1], [5, 2]]}
assert (p.work, p.compulsory) == (24, 20)
tiny = search_threshold(p)  # exponential: tiny domains only
run = replay(p, data, tiny.capacity, ordered_trace(p, [tiny.order]))
assert (tiny.capacity, run.reads, run.writes) == (11, 16, 4)

# For another program, supply its own family of candidate traces here.
widths = ((b, rank_slabs(p, b)) for b in range(1, p.extents["l"] + 1))
width, run = choose_parameter(p, data, 11, widths)
assert (width, run.reads + run.writes) == (1, 28)
```

`choose_parameter` returns `None` if no candidate fits. Its optimum is only within the given family. `search_threshold` instead considers all legal interleavings at compulsory traffic. Neither call derives tight symbolic I/O bounds or minimizes traffic at every capacity.

Run `python3 -m unittest -v tests.test_mttkrp` for the independent numerical and schedule checks. Regenerate the figure with `python3 -m papers.notes.mttkrp_figure`, then compile `papers/notes/mttkrp.tex` with `pdflatex` from the root.

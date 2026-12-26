# 16 · Generalize distributed analysis and test the memory regimes

**Status:** planned; from 2026-12-26 it follows the [engine plan's](../plans/soap-engine.md)
decomposition work. [Roadmap](../plans/09-20.md) · [eight-rank demonstrator](12-schedules.md)
· [general verification follows in 17](../plans/09-20.md#17--distributed-verification).

## Problem and solution

The eight-rank test fixes ownership, work and permitted messages. Real
applications vary all three and may be limited by local storage. Extend
that model as needed by GEMM, MTTKRP and the RI pilot. Keep the symbolic
and memory-dependent theorems as separate research questions.

1. As a user I want to specify supplied copies and required final placement, so a redistribution is neither free nor charged twice.
2. As a researcher I want processor counts, local memory and balance in the hypotheses, so I can tell which regime a proof covers.
3. As a planner I want bounds for individual metrics, so I can compare a later schedule using the same quantity.
4. As a reader of Deinsum I want a derivation and a matching schedule where possible, so “tight” has an explicit meaning.

## Model

Keep the iteration distribution distinct from placement as in Deinsum §V
and the [glossary](../../GLOSSARY.md#distribution-terminology-deinsum-v). Record
allowed ranks and idle ranks, work unit and balance, local RAM `M`, fast
memory `S`, initial copies, final owners, permitted replication, arithmetic
and transformations. Identify the memory touched by communication and
account for staging. Track per-rank and aggregate local reads and writes,
sent and received payload, message counts, work, extra arithmetic and
peak words. Separate a bottleneck maximum from an average. Keep timing,
bandwidth, latency, overlap and hardware observations outside proof terms.

At one rank, network volume is zero and the local result agrees with the
same sequential execution. A replicated input may avoid network traffic;
charge its creation only if inside the run. A missing proof is unknown.
Block unsupported claims rather than calling zero a derived optimum.

## PAR-07 · Vary dimensions and process counts

For general balanced assignments under the [first contract](12-schedules.md#first-parallel-contract),
let `D(W_r)` be a certified necessary footprint for `W_r` distinct
consumer updates on rank `r`. Start from

```text
Q_net ≥ max(0, Σ_r D(W_r) − (N_i N_j N_k + N_j N_l + N_k N_l + N_i N_l)).
```

Check full participation of addresses, the exact work vector and single
owners before using it. When only a range of workloads is known, justify
the extremum over permitted assignments. Account for integer rounding and
finite extents. A lower bound may hold with no equality grid.

**Candidate test family, to prove or correct.** Take `g³` ranks with
`N_i=N_j=N_k=g d`, `N_l=d²/2`, `d` even and `g²` dividing `N_l`.
An equal `(d,d,d,d²/2)` block gives `d⁵/2` updates and `5d³/2`
projected addresses. Split each factor's initial owners and the output's
final owners evenly across the `g²` participating ranks, for example by
column residue. Test whether the bound is attained with
`(3d³/2)(1−1/g²)` sends per rank. Planning checks enumerated owner
incidences, not executions:

| `(g,d)` | Ranks | Maximum sends | Aggregate sends |
|---|---:|---:|---:|
| `(1,2)` | 1 | 0 | 0 |
| `(2,4)` · PAR-06 | 8 | 72 | 576 |
| `(2,8)` | 8 | 576 | 4,608 |
| `(3,6)` | 27 | 288 | 7,776 |

Retry off the divisibility regime without assuming a matching construction.

## PAR-08 · Compare with Deinsum §IV-E

Reconstruct the paper's work, data, fast-local-memory and distribution
conventions and the pin's two decomposition modes. Compare the
[four-projection derivation](10-native-soap.md#controls-for-deinsum-iv-e)
with the printed three-term constraint. Establish what is counted in
`3N_i N_j N_k N_l/S^(2/3)` before translating it to any distributed
quantity. Its lack of an explicit process count does not make it an
aggregate send bound. Even at one rank the expression can be positive.

For each proposed theorem identify which transfers cross the constrained
memory, what can be present at entry or exit, which partial results may
cross a phase or rank, and how the work is balanced. Derive and check
finite corrections and conditions on `N_i,N_j,N_k,N_l,p,S,M`. Distinguish
asymptotic order, leading constant and exact finite attainment. Compare
memory-dependent and memory-independent bounds by maximum only when both
cover the same model and metric. Construct and replay a witness for each
tightness claim; record any missing theorem, differing metric or separation
example explicitly. Revisit U4 without assuming its inferred grid is legal.

## Tests and work order

1. [16/01 · State and exercise ownership and memory](../tickets/16-distributed-bounds/01-model.md).
2. [16/02 · PAR-07 symbolic regime](../tickets/16-distributed-bounds/02-symbolic.md).
3. [16/03 · PAR-08 memory-dependent regime](../tickets/16-distributed-bounds/03-memory-regime.md).

Use one rank, PAR-06, a second divisible grid, uneven work, replication,
root, shards, incompatible placement and insufficient memory. Preserve
independent tiny counts. A rigorously scoped partial result can feed the
verifier; unresolved general tightness does not block engineering.
Collective implementation, search and physical measurements follow later.

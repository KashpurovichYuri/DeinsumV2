# 09 · Compare SOAP proofs and a dense RI-TJK iteration

**Status:** ready for the first tickets. [Roadmap](../plans/09-20.md) ·
[08 closure](../tickets/08-analyze-io/04-shared-products.md#verification) ·
[RI controls](09-ri-sequences.md). Amended 2026-12-26: 09/01–09/05 are closed; the RI pilot tickets and the RI controls are [parked](../plans/soap-engine.md#parked), 09/06 and 09/09 are refocused on the chains, and 09/14 is absorbed by the [engine plan](../plans/soap-engine.md), which now sets the order.

## Problem and solution

The current report derives phase bounds and schedules from one declaration.
A residence proof can answer questions those counts leave open. A chemical
application with a shared input and a shared intermediate also exposes choices
that a single einsum or statement grouping can obscure. Researchers need to
know **which result applies to their execution**, and which decisions the
original analyzer actually made.

Start from the closed sequential implementation. Correct the baseline, then
exercise one selection rule with SOAP counts and an independently justified
residence bound. In parallel develop a small independent numerical pilot and
capture the pinned DaCe choices. Meet at one comparison table.

1. As an analyst I want the strongest applicable result and its proof, so I can distinguish a compulsory floor from a capacity effect or a conditional claim.
2. As a method author I want a new proof to participate in the same selection, so I can change mathematics independently of the cover solver.
3. As a schedule author I want the supplied order and its actual replay, so I can diagnose a family miss at low memory.
4. As a chemist I want one electronic matrix with the right exchange coefficient, so setup, a diagnostic pair and a full Fock build cannot be confused.
5. As a reviewer I want explicit index sums and input identities, so a transpose, duplicate intermediate or missing factor is observable.
6. As a distribution designer I want an auxiliary split with a stated arithmetic and placement, so I can compare one reduction with two on the same data.
7. As an upstream user I want both its chosen path and a controlled fixed path, so I can attribute differences to graph construction, grouping or the responder.
8. As a maintainer I want a smallest failure and a pinned design decision for each mechanism, so later modules can reuse the useful parts of DaCe.

## Benchmark contract

Follow Kashpurovich, Oleynichenko and Stegailov (2026),
[Eqs. (5)–(10) and Algorithms 3–5](https://doi.org/10.14529/jsfi260105).
Use `n=N_AO`, `a=N_aux`, `o=N_occ`, `q=n²`, `p` ranks, `R` iterations.
`m,n′,r,s` are AO indices, `i` occupied, `b` raw auxiliary, `P` transformed
auxiliary. Lowercase `n,p` **inside einsums** label `n′,P`. Store both AO
dimensions explicitly. `S` is fast memory and `M` local RAM, in scalar
words per rank. State the scalar type, bytes per word and storage convention.

| Step | Definition | Einsum |
|---|---|---|
| T, Eq. 8 | `G[m,n′,P] = Σ_b B[m,n′,b] L[b,P]` | `mnb,bp->mnp` |
| TJ, Eq. 9 | `V[P] = Σ_rs D[r,s] G[r,s,P]` | `rs,rsp->p` |
| | `J[m,n′] = Σ_P G[m,n′,P] V[P]` | `mnp,p->mn` |
| TK, Eq. 10 | `H[i,m,P] = Σ_s C[i,s] G[m,s,P]` | `is,msp->imp` |
| | `K[m,n′] = (1/2) Σ_P Σ_i H[i,m,P] H[i,n′,P]` | `imp,inp->mn`, then scale once |
| Electronic result | `Y = J − K` | One observable matrix |
| Optional Eq. 5 | `F = h + Y` | Add the supplied `h` once, with declared grouping |

Use one logical `G` for both builds and one `H` for both exchange reads.
The shared-`H` formula uses the physical AO-pair symmetry to orient the
second factor of Eq. 10. **For nonsymmetric data the table defines the
dense extension.** Test it directly. Test equivalence to the as-printed
indices on symmetric data separately. A transposed storage layout must
implement the same logical access. The ordered diagnostic path reduces
exchange with auxiliary outermost, occupied innermost. The order of an
einsum's labels does not fix a library's floating-point reduction tree.

| Case | Required placement at entry → observable output | Sequential compulsory words with empty fast memory |
|---|---|---:|
| T only | `B,L → G` | `2aq + a²` |
| Iteration, primary | `G,D,C → Y` | `aq + 2q + on` |
| Iteration, diagnostic | `G,D,C → J,K` | `aq + 3q + on` |
| Full Fock, supplied G | `G,D,C,h → F` | `aq + 3q + on` |

At `(8,8,2)` the last three floors are **656, 720, 720**. Equal floors
imply neither equal liveness nor equal thresholds. A one-output run does
not promise one local accumulator. Keep `J` alone, `K` alone and the
[unscaled contraction controls](09-ri-sequences.md) separately labelled.
Until [11](11-reductions.md) implements coefficients and a signed result,
compare the installed package only on the declarations it can express.
Never report the diagnostic pair as a one-output execution.

For the full route start with `B,L`, then `D,C` per iteration. Report
setup, placement/redistribution and each iteration separately, accounting
for retained data across boundaries. Count T once while `B,L` are invariant;
invalidate `G` if either changes. A supplied `G` establishes iteration costs
only. For the raw control declare supplied metric data, with `X=L Lᵀ` for
matched cases, and account for any differences in input preparation. Neither
metric factorization nor ERI generation is part of T.

### Shared cases

Share a versioned description and fixtures, not the implementation of the
reference. Identify the revisions, case and seed, input values or deterministic
generator, shapes, layouts, aliasing, precision, arithmetic, stated tolerances,
contraction path, recomputation, outputs, placement, `p,S,M,R`, and which
inputs arrive replicated. Label unavailable fields. Begin with signed
integer-valued FP64 inputs in `[-3,3]`, NumPy seed 42, and `(1,1,1)`,
`(3,5,2)`, `(4,2,3)`. Include a nonsymmetric orientation discriminator,
a symmetric physical control, an odd unscaled exchange sum and a nonzero `h`.
Check small cases by exact direct sums (or compare twice the result using
integers). Include nonexact floating data for rounding-sensitive checks.

### Reduction controls

Give rank `r` all `G[:,:,P_r]` for a disjoint partition of the auxiliary
indices, and the required `D,C`. Declare whether placement is supplied or
charged. Empty slices contribute the identity. Compare

* `sum_r J_r − sum_r K_r` (two reductions),
* one packed reduction of both matrices (same payload as two), and
* `sum_r (J_r − K_r)` (one matrix).

Require full, disjoint contributions, compatible ownership, communicator
and arithmetic, legal scaling and no separate consumer of either matrix
before eliminating it. Charge alignment and redistribution. Preserve a
strict order unless equivalence is proved; partial sums and regrouping need
permission even on the two-call route. Verify buffer reuse and rounding
independently of the number of calls. This rewrite does not remove a raw
metric transformation.

Choose Allreduce for replication, Reduce for a root, ReduceScatter for
overlapping contributions to shards and no network reduction for complete
local results or one rank. For equally sized chunks an ideal balanced ring
Allreduce of `q` words sends `2(p−1)q/p` per rank. At `n=8,p=4` the three
controls send **192, 192, 96** words per rank for the reductions alone.
These are algorithm costs, not lower bounds or timings. Count unequal chunks
explicitly. Test `p=1,2,3,4`, including `p>a`.

## Core decisions

* Follow the [design and evidence contract](../plans/09-20.md#design-contract).
  Preserve the report's rule snapshot, non-enumerating analysis and lazy
  candidates. Keep the default permission for intermediates. Report the
  ordered compute-once, materialized, unfused baseline explicitly alongside
  default/selective runs. No new required dependency.
* Use the declared accesses, work, projections and `Scope` to check a
  method's assumptions. Keep proof construction with the method, exact
  verification with the certificate, and selection independent of either.
  Preserve the exact check on `CoverProposer` replies. A failed optional
  method cannot remove other valid results. A malformed certificate is
  refused with a reason.
* A threshold `S₀` requires necessity and a replayable floor witness under
  the same rule. Unknown means unknown, even when a family attains the
  floor at some capacity. Compare `Q₀ + proved Δ(S)` with applicable phase
  bounds by maximum. `Δ` is additional traffic, not a stand-alone total.
  An order rejected at `S₀−1` proves only that order did not fit.
* Start with [RI-TJ](09-ri-sequences.md#residence-arguments-to-review).
  Preserve `min_capacity_at_compulsory_traffic` as a tiny strict oracle.
  Keep the second-completion argument under recomputation and the
  three-auxiliary excess proof independently reviewable. The joint MTTKRP
  budget estimate of 2,365 at `8⁴,S=8,X=19` is research.

## Upstream comparison

Use the [pinned harness](../../repro/upstream-soap/README.md) at DaCe
`7688e07e522aaeeae91d216bd856d3fcfa2b9a97`. Keep new RI adapters and tests
under its `ri_tjk/`, with distinct `observed/` directories per case, route
and responder. Keep baseline observations. Use the existing clean-checkout
attestation for both repositories. Separate exploratory runs, failures
and complete records. Preserve the first failure before changing an adapter.

Record entry point, graph origin and solver independently. The public
`deinsum()` takes one expression and starts its own solver. The harness
uses `sdfg_gen` and an SDG with a replaceable responder. An explicit stateful
dataflow graph (SDFG) supplied to `SDG(sdfg, solver)` tests that graph;
it cannot establish automatic path selection. Use the open responder first.
Label its supplied formulas, direct returns, unsupported requests, errors
and timeouts. Keep genuine replies or a cache separate if available.
There is no requirement for MATLAB. Two methods using the same closed
form are not independent mathematical evidence.

| ID | Stage | Experiment |
|---|---|---|
| U0 | 09 | Re-run GEMM, fusion and MTTKRP; compare graphs, groups, requests and replies. |
| U1 | 09 | Let upstream choose T `mna,ap->mnp`, TJ `mnp,rsp,rs->mn`, TK `msp,is,ntp,it->mn`. Check repeated G and C storage, H reuse and external scaling. |
| U2 | 09–10 | Supply the table's paths for individual components. Validate graphs numerically. Isolate path, grouping and solver changes. |
| U3 | 11–12 | Supply a connected iteration with one G, one H, signed result and one output; compare a pair of outputs and a second graph including T. |
| U4 | 12, 16–18 | Ask for grids without imposing the auxiliary split. Inspect rank demands, emitted communication and redistribution independently. |
| U5 | 13–15, 19–20 | Vary symmetry, storage and repetition individually; finish matched cases and retain failures. |

For each attempt retain exact command, revisions, environment, seed, effective
parameters, raw JSON/log, graph or construction script, solver exchanges,
emitted code if any, failure stage and summary. Include domains, data, work,
candidate and selected groups, `Q`, intensity, inner/outer tile, streaming
dimension and rank-local demands where exposed. Classify decisions as
**automatic**, **supplied by adapter**, **unsupported**, **failed** or
**untested**. Preserve absent values. A fused group does not establish
storage reuse. Label separately a grid, generated code and measured traffic.

**Planning observations only.** T and shared-input TJ constructed locally;
shared-input TK failed with `KeyError: 'n'`. A small reproducer was
`sdfg_gen("m,n->mn", [x,x])` with one `x=np.array([1.,2.])`. Independent
operand copies can construct a graph with distinct exchange intermediates.
These are U1 test leads, not attested RI observations or an equivalent fix.

## Work order

Ticket links carry the exact blockers and acceptance checks. RI aliases
refer to the [existing chemistry work](../plans/09-20.md#ri-integration).

| Ticket | Deliverable |
|---|---|
| [09/01](../tickets/09-analysis-and-ri/01-streaming-axis.md) | Correct the unequal-extent stream/cut choice |
| [09/02](../tickets/09-analysis-and-ri/02-proof-controls.md) | Reconcile certificate counts, explanations and regression coverage |
| [09/03](../tickets/09-analysis-and-ri/03-baseline.md) | Freeze corrected package and note controls |
| [09/04](../tickets/09-analysis-and-ri/04-benchmark.md) | Share benchmark cases and contracts |
| [09/05](../tickets/09-analysis-and-ri/05-reference.md) | Reproduce independent signed reference results |
| [09/06](../tickets/09-analysis-and-ri/06-upstream-controls.md) | U0: recapture controls |
| [09/07](../tickets/09-analysis-and-ri/07-upstream-paths.md) | U1: inspect path and identity choices |
| [09/08](../tickets/09-analysis-and-ri/08-fixed-paths.md) | U2: compare supplied paths |
| [09/09](../tickets/09-analysis-and-ri/09-dace-decisions.md) | Record DaCe decisions through decomposition and code generation |
| [09/10](../tickets/09-analysis-and-ri/10-virtual-ranks.md) | Run auxiliary partitions and reduction controls |
| [09/11](../tickets/09-analysis-and-ri/11-ri-cross-check.md) | Compare RI-01 diagnostics with the independent reference |
| [09/12](../tickets/09-analysis-and-ri/12-permitted-threshold.md) | Check RI-TJ necessity under recomputation |
| [09/13](../tickets/09-analysis-and-ri/13-three-auxiliaries.md) | Investigate sharp excess for three auxiliaries |
| [09/14](../tickets/09-analysis-and-ri/14-proof-selection.md) | Select applicable proofs independently of method |
| [09/15](../tickets/09-analysis-and-ri/15-small-memory.md) | Recover a low-memory multistatement schedule |
| [09/16](../tickets/09-analysis-and-ri/16-comparison.md) | Publish the first matched evidence and decide the next cases |

## Verification and limits

Exercise public report, trace, replay, tiny search and command examples as
in [08](08-analyze-io.md). Check a renamed declaration, unequal axes and a
changed premise. Retain independent index sums, not just comparisons between
two callers of the same machinery. Preserve negative results and link
evidence in each ticket. Research tickets 12–13 do not block the comparison.
No general distribution search, new arithmetic in ordered replay, optional
solver dependency in the core, or MPI measurements in 09.

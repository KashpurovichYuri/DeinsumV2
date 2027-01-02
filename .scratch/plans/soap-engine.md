# SOAP engine · fundamentals, then chains

**Agreed plan, 2026-12-26.** Starting point: `main` after the RI pilot was
fast-forwarded into it, with [09/01–09/05](../specs/09-analysis-and-ri.md)
closed. This plan amends [09–20](09-20.md) from stage 09's remaining work
onward: the RI pilot and the RI controls beyond RI-TK are parked, the
[stage 10](../specs/10-native-soap.md) tickets are superseded, and stages 11
and 12 are re-pointed. It is a map, not a spec: decisions are recorded, the
work is listed as typed tickets, and what is still fog is listed as such.
Translate it with `to-spec` and `to-tickets`, one mathematical milestone at
a time. Ticket types: **research** reads code or papers to surface a fact,
**grilling** settles a decision in conversation, **prototype** makes a small
artifact to react to, **task** is work that must happen first.

## Goal

Fixed on 2026-12-26. The RI program, in variations to be chosen later, is
what we want to analyse and work with. To get there, rebuild Deinsum's method
as a native SOAP engine in DaCe's shape, extended to multi-statement programs,
so that any statically analyzable loop-nest program gets an automatic and
checkable I/O analysis: for a stated **execution contract**, a certified
lower bound, a tile, a schedule that replays and a decomposition as data.
Every number either matches the pinned DaCe/Deinsum pipeline or names the
difference.

RI-TK (`is,msp->imp` then `imp,inp->mn`) is the first RI variation and a
deferred application, not a gate for the general SOAP engine. No bound for it is known to us: what the engine
states for it is a result to derive under each contract, not a reference to
check against. The other controls are 2MM (`ij,jk,kl->il`), the chain Deinsum
works through in its §II (`ijk,ja,ka,al->il`), and, for the single-statement
layers, GEMM, a stencil and LU from SOAP's Table 2.

## Current core checkpoint

The [architecture and validation review](../../papers/notes/architecture-validation.md)
sets the next engineering checkpoint: one common typed certificate
and proof-selection contract, followed by shared SDG/mixed-supply
analysis, affine/multi-writer coverage, and replayable legal tiles.
Do not prioritize the RI-TK application yet. Keep representative
SOAP controls rather than requiring a full PolyBench census. The
[shared-factor gap study](../../papers/notes/shared-factor-gap.md) is
an open source/pin reconciliation: native full SYRK and Cholesky have
matching whole-schedule asymptotics along specified growing families.
Preserve both under their named models.

**2027-01-02 checkpoint.** The proof-only selector now supports native
unique-writer programs, strict ordered physical versions, fixed-CDAG
recomputation and strict sweeps. The [einsum frontend](../../papers/notes/einsum-front-end.md)
lowers new binary contraction paths; the [vertex proof](../../papers/notes/vertex-projections.md)
establishes address-union caps and selected fresh final lineages.
Fresh coordinate single-statement covers now support arbitrary rank and
operand count; repeated incidence columns are compressed exactly.
Half-covered binary forests support arbitrary free/reduction/batch
bundles and depth-one producers (finite cap, no long-depth bulk term).
The [original-method audit](../../papers/notes/shared-factor-gap.md)
reproduces independent-role charging on explicit records, while full
scaled SYRK has matching native lower/upper asymptotics under the stated
contract. [First-terminal marks](../../papers/notes/vertex-projections.md)
recover the strict LU and Cholesky coefficients under fixed-CDAG vertex
repeats. The [panel-pair Cholesky schedule](../../papers/notes/cholesky-panel-pairs.md)
now attains the weaker native term on a growing family, without
recomputation or reassociation.
[Physical streamed tiles](../../papers/notes/streamed-tiles.md) implement
materialized stages, full/intermediate and resident block sizes,
contiguous reduction blocks and independent replay, leading-term
proof on GEMM and a bundled contraction, and the right order (not
exact coefficient) on a short-inner-axis three-factor growth family.

Next: (1) partial accumulator and invariant operand lifetimes and fusion,
with analytic traffic and actual trace checks; generalize group supply
beyond the half-covered forest and strengthen depth-one local supply;
(2) full pinned SDFG access/SSA/solver capture, general generated-data
reuse, versioned/multiwriter and affine projections; (3) define Deinsum
grid ownership and redistribution records
and validate on virtual ranks. Keep RI deferred and don't claim general
SOAP optimality from this initial physical policy.

## What should be achieved

1. **Fundamentals in our terms.** The single-statement theory and the
   multi-statement generalization restated and proved for our model,
   including where the pin's shortcuts (merged ranges, largest member's
   work) are or are not bounds. Evidence: two notes with derivations, and
   the exploratory questions below answered with source lines.
2. **A general program model.** Statements with access offsets, n-ary
   operations, in-place versions and parametric or triangular domains, plus
   the three projections that bring a program into the SOAP class. Evidence:
   LU, a stencil and a convolution analysed beside GEMM.
3. **The engine.** Einsum text goes in; the pin's stages and names produce
   records, tiles and a decomposition record. Evidence: for GEMM, fusion,
   MTTKRP, 2MM, the §II chain and RI-TK, our records equal the pin's or
   differ with a stated reason.
4. **Two contracts, named on every result.** Ordered traces stay as they
   are. SOAP's class, any order, gets schedules that replay can check.
   Evidence: the same schedule rejected under one contract and accepted
   under the other, and every existing count checked for both.
5. **Known answers reproduced or explained, where they exist.** `2N³/√S`
   for GEMM and `4N³/√S` and `6N³/√S` for 2MM and 3MM from SOAP's Table 2,
   and `3N⁴/S^{2/3}` for MTTKRP from Deinsum's §IV-E, each under its
   contract, each with a schedule that attains it up to the stated constant
   or an explicit gap. For RI-TK the engine's statement under each contract
   is itself a result; what the package's covers suggest is a starting point
   to check.
6. **The chains' distributed skeleton as data.** Grid per group, local
   domain, ownership, reduction and redistribution points, with joint or
   independent grids stated and what is costed stated.

**When the framework is done.** Agreed on 2026-12-27: correctness and
generality come before any analysis of RI, and concrete programs and their
optimization come next. The framework is done when, for the controls (GEMM,
fusion, MTTKRP, 2MM, the §II chain, LU, a stencil and a filter), every
declaration in SOAP's class plus the three projections is accepted and every
other refused with a reason; every bound the engine states carries a
checkable certificate, and every tile it derives replays as a schedule or is
reported as not yet legal; the published answers, Table 2's rows and
Deinsum's MTTKRP term, are reproduced with an attaining schedule up to the
stated constant or their gap is stated; and for GEMM, fusion, MTTKRP, 2MM and
the chain the engine's records equal the pin's or name the difference. Only
then are the RI variations declared and analysed. No RI survey, early
statement or tracer bullet interrupts the fundamentals on the way.

## Decisions so far

1. **Pipeline shape.** Rebuild the pinned estimator's stages and names inside
   the package, fed by an einsum front end, backed by the existing certified
   solver, counts and replay. The pinned DaCe itself is not forked: it needs
   Python 3.10 and carries the DaCe core, SymPy and a MATLAB process.
2. **Two execution contracts.** The ordered model stays. SOAP's class, any
   topological order with recomputation free, becomes a named contract with
   its own schedules and checks. Every bound names its contract. So `4N³/√S`
   for 2MM and the pin's fused result are statements about different
   contracts, and neither is read as a bound on the other's traces.

   *Found by A2 on 2026-12-26, to be settled with the user:* by the paper,
   SOAP's class is any topological order of a fixed CDAG with recomputation
   free; it never reorders a reduction
   ([note, 2.3](../../papers/notes/soap-restatement.md)). So a bound for
   SOAP's class bounds the ordered contract's traces too, and "neither is
   read as a bound on the other's traces" holds in one direction only. The
   (J,K)-tiled MTTKRP order is a schedule of neither class for the CDAG
   whose reduction runs in row-major order: it belongs to a CDAG declared
   with tiled chains. The second contract then asks for no new permission of
   replay; the ordered replay under the default rule checks its schedules.
   **Settled with the user on 2026-12-26:** the contract's spec is deferred
   until the engine states its first bound and has to say what it covers;
   replay is not developed for the contract meanwhile, and A3 proceeds from
   A2's note without it. The two defaults are taken as agreed.
3. **Front end.** Einsum text: one multi-operand expression or several
   statements. The contraction path comes from the user or from opt_einsum,
   becomes an explicit `Program` and is recorded as a decision.
4. **Dependencies.** Allowed, each behind a seam so it can be swapped.
   Assumed until a ticket says otherwise: SymPy is a regular dependency for
   symbolic expressions; certificates and replay stay on exact rationals
   from the standard library, so a symbolic backend never touches a proof;
   opt_einsum and HiGHS stay optional.
5. **Layout.** Modules mostly mirror the pin: a `soap/` subpackage named
   after its modules (`deinsum.py`, `sdg.py`, `soap.py`, `io_analysis.py`,
   `solver.py`), on top of the existing verified modules.
6. **Decomposition.** Recorded from the pin first, then implemented as data:
   grid, local domain, ownership, reduction sets and redistribution points.
   No MPI code and no communication replay in this plan.
7. **RI beyond RI-TK waits for the fundamentals.** The RI program is the
   goal; its other variations wait, and their tickets keep their paths. See
   [Parked](#parked).
8. **Chains are controls, fundamentals come first.** Exploring how 2MM and
   RI-TK can be analysed through our framework, DaCe's or both is the work.
   The known answers are those published for GEMM, 2MM, 3MM and MTTKRP, each
   under its contract. RI-TK has none: its bounds are results to derive. The
   contract or rule each statement needs is an output, not a premise.
9. **The framework first.** Fixed on 2026-12-27: the correctness and
   generality of the engine are the first object; the RI program, its
   variations and their optimization are the next, taken up when the
   framework is done as defined above. An RI declaration that exists
   meanwhile is a control of declaration shape only, and is corrected to the
   benchmark contract's where it departs from it.

## Notes

### Reviewing the pin before an interface is settled

Agreed on 2026-12-27. Before each ticket that rebuilds a part of the pinned
estimator, review that part of the original DaCe code with the `code-review`
skill's two axes, as fresh read-only reviewers. On code that is not ours the
axes read: **Spec**, the section of the SOAP or Deinsum paper that defines the
stage, so a shortcut is told from the method (merged ranges, a largest
member's work, a pruning rule, a sampled comparison); **Standards**, the smell
baseline alone, since the repository's documented standards do not bind
upstream, to see which structure is worth taking and which is a hazard to
refuse (a bare `except`, an exit on a solver's error, dead strategies, a mode
compared as a string). The report names adopt, adapt or replace per mechanism
with source lines and a check, and the ticket's decisions cite it. Where to
run it: 13/04 and 13/05 on ranges, access offsets and SSA dimensions
(`update_ranges`, `_get_SSA_dim`, `AccessParams`); A4 on `solve`,
`parse_solution`, `simplify_dom_size` and `solver.py`; A5 on the overlap rules
(`eq_accesses`, `add_edge_to_statement`); A7 on `recursive_SDG_subgraphing`,
which [09/09](../tickets/09-analysis-and-ri/09-dace-decisions.md) already
reads; A8 on `compare_st` and `calculate_IO_of_SDG`; B1 on `create_schedule`;
B2 and B3 on `init_decomposition`, `get_data_decomposition` and `deinsum.py`;
C1 on `einsum_to_sdfg.py`.

### What the engine needs before it can analyse any program

| Layer | SOAP paper | Pin | Ours today | Missing |
|---|---|---|---|---|
| 1. Execution model | CDAG, red-blue pebbling, any order, recomputation free (§2.1) | inherited | ordered traces, recomputation by rule | a second contract; unordered schedules that replay can check |
| 2. X-partition framework | cut every X−S moves; dominator and minimum sets (§2.2) | inherited | phase counts per statement | the program-level version for parts that span statements |
| 3. Statement model | access vectors with constant offsets, n-ary, domains depending on outer loops (§3) | from the SDFG | binary statements, one axis per dimension, rectangular domains | offsets, n-ary, triangular and parametric domains, versions |
| 4. Single-statement theory | Lemmas 1–4, problem (8), budget minimisation, inequality (9) (§4) | MATLAB | cover LP and AM–GM; exact for monomial data | non-monomial data (stencils), extent caps, integrality, symbolic solve |
| 5. Projections | disjoint sets, version dimension, non-injective overlap (§5) | partly | union charge for a tensor read twice | the three rules as checkable transformations |
| 6. Multi-statement | SDG, subgraph statement, Lemma 5, Theorem 1, all subgraphs (§6) | recursion with exclusion rules | graph, connected sets, group reference, maximum over groups | restatement and proof in our terms; subgraph statement's domain and work; validity rules; enumeration |
| 7. Bound to schedule | tile from X₀, may be invalid (§4.5) | `create_schedule`, `init_decomposition`, MPI code | integer boxes checked by replay | X versus S, legality under dependencies, decomposition as data, communication model |
| 8. Front end | Python and C through DaCe | SDFG → SDG | hand-written `Program` | einsum text now; loop nests later |
| 9. Solver | symbolic | MATLAB | exact LP, HiGHS optional | a symbolic backend for layers 4 and 6 |

Three facts fix the order:

- **Layer 6 is not a drop-in.** The paper defines a subgraph statement as "a
  single SOAP statement", but two statements with different loop domains are
  not one loop nest. The pin merges their ranges and takes the largest
  member's work. That is where a fused 2MM group gets an intensity no legal
  schedule attains. *Corrected on 2026-12-26 by R2:* the pin never forms a
  fused 2MM group, its first pruning rule skipping it, and the fused
  statement driven by hand yields no real intensity at all; the
  three-statement group of the §II chain, also driven by hand, is the case
  that yields an intensity no schedule attains (`ρ = J·K`). The two-member
  group the pin does form, in that chain and in MTTKRP, has a loose but valid
  bound in SOAP's class.
- **Layer 7 is acknowledged as open.** The paper says the derived tiling
  "might be invalid" because loop-carried dependencies are ignored. Our
  ordered contract is where that bites: its replay rejects the (J,K)-tiled
  MTTKRP order as out of order, and the best legal orders scale as `N⁴/√S`,
  not `N⁴/S^{2/3}` ([note 3](../../papers/notes/mttkrp.tex)).
- **"Any program" means SOAP plus the three projections.** Everything else
  needs assumptions, as the paper says in its Section 3.

Our cover inequality already bounds the work of any point set by its
projections ([note 5](../../papers/notes/certified-covers.tex)). It
coincides with the paper's problem (8) wherever each access is a projection
with no offsets; it says nothing about stencil offsets, and the paper's exact
finite expressions say nothing about arbitrary sets. A2 states this precisely.

### What the exploratory work should settle

| Question | Settled by | What is known before the work |
|---|---|---|
| Which optimization problems does Deinsum pose for 2MM, which subgraphs are considered or excluded, and on what grounds? | R2, A6, A7 | The pin's recursion merges siblings that share an input and producers into consumers. It stops at a reduction edge, at an array read through two base accesses, at a set that is not compact, and by two pruning rules. **Settled by R2 on 2026-12-26:** the pin does not fuse 2MM's two GEMMs; its first pruning rule, `sdg.py:1219-1220`, skips every producer that accumulates with an intensity depending on `S`, and it reports the sum of the GEMM bounds, SOAP's `4N³/√S`. Driven by hand past the rule, the fused statement takes `free_parameter` and yields no real intensity, and `compare_st` raises. |
| How is `4N³/√S` derived, and what role does the intermediate play? | A8, control on 2MM | SOAP's Table 2 gives `4N³/√S` and, for 3MM, `6N³/√S`, the sums of per-GEMM bounds. Its Theorem 1 takes each array's best intensity over the subgraphs containing it, which is where the intermediate enters. Unverified derivation: under one shared phase budget the two GEMM caps add to at most `(X/3)^(3/2)`, which gives `4N³/√S` when the intermediate is made once. This is the joint cap the package now refuses. [Fixed by the user on 2026-12-29: the sums are the paper's numbers, not our route; 2MM and 3MM are analysed as multi-statement programs in their own right, through the SDG, its subgraph statements, their joint intensities and Theorem 1 in our terms, and their Table 2 terms are compared against the paper as outputs, never summed from GEMM's result. Whether that analysis runs before or after A4 is the decision the close of the statement model brings.] |
| How is a distributed schedule for the chain obtained, and are the grids optimised jointly? | R1, R2, B2, B3 | Each selected group gets its own grid from `init_decomposition`, computed independently, for p in {1, 2, 4, 8} at size 1024 and S=1024, in a memory-dependent and a memory-independent mode. Deinsum's §II shows two groups, two grids, an allreduce and a redistribution. **Settled by R1 and R2 on 2026-12-26:** computed independently, memory-independent only, and the records now hold the grids and the program text; RI-TK's two grids leave two of eight ranks idle each. |
| Is redistribution costed when the solution is selected? | R1, R2, B3 | `compare_st` scores groups by `Q = V/ρ` sampled at S=10000. Redistribution, allreduce and subgrids are emitted afterwards in code generation. **Confirmed by R2 on 2026-12-26:** `utils.py:305-338` and `sdg.py:1332`; the program's number is the sum of its groups' `Q`, and no collective is in it. |
| How does the same analysis apply to RI-TK? | A7, A8, B2 | No bound for RI-TK is known to us. The second statement reads `H` through two base accesses, which is where the pin's rule stops fusion, so the pin should keep two groups. The package's covers give `ρ = √S/2` for the first statement and `ρ = √S` for the second. Under the ordered contract's strict rule their counts are certified; under its default rule none is, because `H` is a reduced intermediate. What the engine states for RI-TK under each contract is a result. **Corrected by R1 and R2 on 2026-12-26:** the pin keeps two groups, by the first pruning rule rather than the two-base-access test, which sees one access; it returns `√S/2` for both statements, where the package's covers give `√S` for the second, a difference to state when the engine's record is derived. |

## Tickets

| # | Ticket | Type | Blocked by | Deliverable |
|---|---|---|---|---|
| A0 | Merge the RI pilot into `main`, park the RI tickets, write this plan | task | – | Done on 2026-12-26 |
| A1 | Execution contract | grilling | – | Decided on 2026-12-26. To write: what a trace is in SOAP's class, what replay checks there, how a result names its contract, and the least arithmetic permission the class needs. A2's note, 2.3, answers the first, second and last from the paper; the spec is deferred by the user on 2026-12-26 until the engine states its first bound |
| R1 | Captures of 2MM, the §II chain and RI-TK on the pin | task | – | Done on 2026-12-26 at `18f844d`, from the harness at `e5ad976`; [09/06](../tickets/09-analysis-and-ri/06-upstream-controls.md#r1-the-captures-of-2026-12-26) records the checks and deltas. The harness gained the generator's grid sampling and program text as two stages |
| R2 | The pin's rules read with 2MM and RI-TK as examples | research | – | Done on 2026-12-26; [09/09](../tickets/09-analysis-and-ri/09-dace-decisions.md#reading-of-2026-12-26-the-pins-rules-with-2mm-and-ri-tk-as-examples) holds the adopt, adapt or replace table with source lines, the three traces and the generated code, each computed fact executed |
| A2 | SOAP §§2–5 restated in our terms | research | – | Done on 2026-12-26: [the note](../../papers/notes/soap-restatement.md), with its closing table and [what it changes here](../../papers/notes/soap-restatement.md#10-what-this-changes-in-the-plan). Lemma 3 as printed needs a side condition; the note proves a clipped form |
| A3 | General statement model | prototype (partial row coverage) | A2 (A1 deferred) | Access vectors with offsets, n-ary statements, accumulate versions, parametric and triangular domains; the ordered replay still checks ordered traces. Specified on 2026-12-26 as [13 — Declare general statements](../specs/13-domains-and-accesses.md), approved by the user, with seven tickets; 01, 02 and 03 closed on 2026-12-27, 04 on 2026-12-28 and 05 on 2026-12-29, then 07 and 06. **Follow-up in progress:** the actual 3MM source fork and independent value ledger are verified (21 declarations); only eight PolyBench names currently have related controls. See [census](../../papers/notes/soap-table2.md#table-2-targets) and [13a](../specs/13a-symbolic-terms.md). [Expanding all 38 source rows](../tickets/13a-symbolic-terms/04-source-census.md) is deferred; target representative projection and version cases first |
| A4 | General single-statement solver | prototype (partial) | A3 | [13a](../specs/13a-symbolic-terms.md): exact symbolic work, cover cap and continuous budget/intensity for a fresh unshifted statement, finite phase check. Four comparison terms match on declared models. [Extent-aware caps](../tickets/13a-symbolic-terms/03-extent-aware-envelope.md) implemented: exact augmented-cover vertices, dominance conditions and finite counts. [Jacobi sweeps](../tickets/13a-symbolic-terms/05-jacobi-space-time.md) and 1D translated input images, symbolic compulsory and retained capacity implemented; [space-time proof](../../papers/notes/jacobi-space-time.md) derives the coefficient with finite boundary correction and strict replay. General affine domains and coefficient-optimal tie selection remain open. See [proof and comparison](../../papers/notes/symbolic-a4.md). |
| A5 | Projections | prototype (partial) | A3 | [Version roles](../../papers/notes/version-projections.md): LU coefficient, weaker Cholesky/triangular SYRK and explicit overlap counterexample. [Affine pair image](../../papers/notes/affine-projections.md): exact multiplicity and rectangular image, arbitrary-subset bounds. Full affine declarations and convolution phase analysis remain open. |
| A6 | Multi-statement generalization | pilot (partial) | A2, R1, R2 | [Joint product path proof](../../papers/notes/joint-products.md) derives 2MM and 3MM terms under compute-once at one common X. [Mixed supply](../../papers/notes/joint-mixed-supply.md) now covers native intermediate recomputation for the shallow 2MM/fork and obtains the same leading coefficients under long reductions. [Recursive supply](../../papers/notes/recursive-supply.md) now derives those caps on arbitrary-depth coordinate product incidence forests, including shared intermediates and inputs; arbitrary-rank half-covered bundles now supported; cyclic incidence, non-half-covered/n-ary forests, general SDG combination, vertex-level contract and Theorem 1 remain open. |
| A7 | SDG engine and enumeration | prototype | A6, A3 | Original-program subgroup views and connected product-forest proofs now implemented ([ticket 13a/11](../tickets/13a-symbolic-terms/11-sdg-boundaries.md)); expanded support versus protected import scopes, no fabricated compulsory outputs. General SDG enumeration beyond dependency-connected sets and mixed rank/versions remain open. RI-TK deferred. |
| A8 | Program-level accounting | prototype (typed native selection) | A6, A7 | [Proof-only selector](../../papers/notes/proof-selection.md) chooses applicable finite counts with provenance; selects supported connected subgroups on demand; general SOAP Theorem 1 remains open. Absorbs [09/14](../tickets/09-analysis-and-ri/14-proof-selection.md) |
| A9 | Several statements writing one physical array | prototype (strict ordered versions) | A3, A7 | [Ordered writers](../tickets/13a-symbolic-terms/12-ordered-writers.md) implemented: separate IDs, address/version, shared outer prefix, diagonal geometry, finite source/replay oracle. [Full LU/Cholesky proof](../../papers/notes/ordered-writers.md) derives symbolic stage work and checks finality against all writers; LU matches its leading coefficient and Cholesky retains the known gap. Separate first-terminal certificates now recover the strict role cap under fixed-CDAG vertex repeats. The [2020 LU §6 comparison](../../papers/notes/recomputation-contracts.md) general generated-data reuse and per-rank argument, general affine source/compulsory analysis and complete PolyBench declarations remain open. Native Cholesky has a panel-pair attaining growth family. |
| B1 | Tiles to legal schedules | partial | A4, A8 | [Architecture](../../papers/notes/tiling-architecture.md) and [physical streamed tiles](../../papers/notes/streamed-tiles.md) implemented with exact footprint, traffic and replay; contiguous reduction blocking and tensor block ledgers implemented; general dependency-aware fusion, in-place planning and attaining schedules remain open |
| B2 | Decomposition as data | prototype | R2, A7 | Grid, local domain, ownership, reduction sets and redistribution points for both chains, equal to the pin's record or different with the reason |
| B3 | Grids and communication cost | research, then prototype | B2 | Whether grids are chosen jointly or independently; what each collective and redistribution costs; what is charged |
| C1 | Einsum front end | prototype | A7 | Text and opt_einsum as a convenience; records equal to the pin's. Not needed by phase A |
| C2 | Loop-nest front end | later | A3, A7 | Python or C programs; whether DaCe's front end is reused in its own environment |

Where the existing tickets go:

| Existing | Becomes |
|---|---|
| [09/06](../tickets/09-analysis-and-ri/06-upstream-controls.md), [09/09](../tickets/09-analysis-and-ri/09-dace-decisions.md) | R1 and R2 |
| [09/14](../tickets/09-analysis-and-ri/14-proof-selection.md) | A8, without its RI dependency |
| [10/01–10/05](../tickets/10-native-soap/01-problem.md) | Superseded. The cap inversion, constrained tiles and finite integration return after A4 and B1 |
| [11/01](../tickets/11-reductions/01-partials.md), [11/02](../tickets/11-reductions/02-repeat-work.md) | The least permission SOAP's class needs, moved ahead of the chain work |
| [12/01](../tickets/12-schedules/01-ordered.md), [12/02](../tickets/12-schedules/02-relaxed.md) | B1 |
| [12/03](../tickets/12-schedules/03-upstream-grid.md) | B3 |
| [12/04–12/09](../tickets/12-schedules/04-contract.md), [16/01–16/03](../tickets/16-distributed-bounds/01-model.md) | After B2 and B3, re-pointed then |

## Parked

RI beyond RI-TK, and the rest of the earlier plan, wait for the fundamentals.

| Parked | Kept for |
|---|---|
| [RI-01…RI-08](../tickets/09-ri-sequences/01-declare-the-six-sequences.md) | When the fundamentals land; RI-TK already runs through the engine as a control, and the other variations follow it |
| [09/07](../tickets/09-analysis-and-ri/07-upstream-paths.md), [09/08](../tickets/09-analysis-and-ri/08-fixed-paths.md), [09/10](../tickets/09-analysis-and-ri/10-virtual-ranks.md), [09/11](../tickets/09-analysis-and-ri/11-ri-cross-check.md), [09/12](../tickets/09-analysis-and-ri/12-permitted-threshold.md), [09/13](../tickets/09-analysis-and-ri/13-three-auxiliaries.md), [09/15](../tickets/09-analysis-and-ri/15-small-memory.md), [09/16](../tickets/09-analysis-and-ri/16-comparison.md) | The RI pilot; the benchmark cases and reference under `benchmarks/ri/` stay versioned |
| [11/03](../tickets/11-reductions/03-signed-output.md), [11/04](../tickets/11-reductions/04-connected-graph.md) | `J − K` and its connected graph |
| Stage 19 | RI integration |

Parking RI changes no closed record. `benchmarks/ri/` keeps the paragraph
it has in the project instructions.

## Not yet specified

- The subgraph statement's domain and work when its members have different
  loop domains (A6).
- Which subgraphs are valid in theory and at the pin, and what fusion costs
  in extra arithmetic (A6).
- How SOAP's class is scheduled and checked. A2's note, 2.3, states what the
  paper assumes: any topological order of a fixed CDAG, any vertex
  recomputable, compute free, reassociation excluded by construction. What
  remains for A1 is which of our counts carry to that class, and how a result
  names its contract (A1).
- Extent caps in the supported cover family are now certified (A4). Exact
  clipped equality tiles, integrality and non-monomial objectives remain open
  (A4/B1); a valid cap is not an attaining tile.
- General physical tile fit, policy and legality under ordered reductions (B1); a first fresh-stage streamed policy with exact counts and replay is implemented; dependency-aware reduction blocking and fusion remain open.
- Joint or independent grids, and what is charged (B3).
- Whether the loop-nest front end reuses DaCe's (C2).
- Which RI variations follow RI-TK, and in which contract each is stated.
- How recomputation and arithmetic are defined in SOAP's class: answered
  with the paper's lines by A2's note, 2.3; the two defaults assumed in the
  [handoff](../HANDOFF.md#seams-for-the-contract) are consistent with them and
  stricter, and the user took them as agreed on 2026-12-26.
- Stage and ticket numbering once translated to specs.

## Out of scope

Executable MPI code, communication replay on ranks, general SDFG programs
beyond the loop nests SOAP defines, sparse and data-dependent accesses,
symmetry and packed storage, thresholds and excess below compulsory traffic,
PAR-07 and PAR-08 research, the RI variations after RI-TK, and stages 14, 15,
17, 18 and 20, which stay with the roadmap. Stage 13's domains enter through
A3.

## Project instructions

Changed on 2026-12-26 at the user's request. The goal paragraph names the
engine, the RI program and the contracts; the chains are the first controls;
this plan governs until its phases land and the roadmap follows;
certificates and replay keep the standard library while other dependencies
sit behind seams; RI's later variations wait for the fundamentals. The
roadmap's own line, "The installed default needs only the Python standard
library", stays until the dependency decision's ticket lands.

## Closing a phase

The [roadmap's gates](09-20.md#closing-a-stage) apply: one mathematical
milestone per review, `to-spec` then `to-tickets` before implementation, a
pinned range reviewed by `code-review` on both axes, and commands, inputs,
revisions, independent checks, failed controls and residual questions linked
from the tickets. Never close a research claim on numerical agreement alone.

# B1–B3: From phase geometry to executable tiles and schedules

**Decision, 2027-01-02.** Introduce a one-way dependency from proof to
geometry to schedule generation to validation. Do not construct schedules
inside `analyze_certified`, and do not weaken a certified lower bound
when a schedule family has no fit. The first geometry adapter is
`deinsum.tiling.propose_tile_seeds`; executable planning now has a separate first materialized-stage policy
in `tile_planning.py` and independent lowering in `tile_schedules.py`. This applies to all controls, not just GEMM.

## What to take from SOAP and the original DaCe implementation

SOAP 2021 §4.5 builds a tiling from the optimum of the phase problem (8)
and states that it may be invalid because of loop dependencies. Its
analytical X-partition is not an execution trace. Deinsum 2022 §II has
two levels of domain decomposition, and communication between the
groups is a separate concern.

In the original `dace-soap-merge-master` snapshot,
`dace/transformation/estimator/soap/soap.py:249–272`,
`SoapStatement.create_schedule` chooses a streaming dimension
using the largest inner side evaluated at Ss=100 (non-reduction
axes replaced by 1 if reducing), solves V = p * local_volume
for the corresponding outer side, then overwrites the inner side
with a symbolic streaming marker. The subsequent
`init_decomposition` (lines 274–340 and following) floors
partition dimensions, solves for an unknown side or effective Ss
according to the memory-dependent/independent mode, specializes,
ceilings and clips overlong sides.

Adopt the distinction between partition geometry, streaming and
processor-local domain. Adapt the ranking to actual symbolic regimes
and legal reduction orders rather than a fixed sample. Replace implicit
mutation of the analytical tile and unverified rounding with separate
immutable records (retain original geometry), explicit integer candidates,
ownership/provenance and independent verification. A pin-compatible
proposal remains useful as a comparison, not as a proof of legality.
No general nonlinear optimizer need be implemented to mirror MATLAB:
use exact closed forms or the certified cover family where possible;
for other objectives introduce a solver proposer (e.g. SymPy exact
algebra, SciPy/HiGHS numerical or an optional Scilab/MATLAB bridge)
whose answer is independently checked. A numerical local optimum
can generate a seed but cannot certify a global analytical envelope.

## Proposed interfaces and invariants

Proof, geometry and fresh-stage streaming are implemented; fusion,
general ordered-domain schedules and distributed planning below remain design.

| Layer | Responsibility | Output / invariant |
|---|---|---|
| Declaration and SDG (`model.py`, `graphs.py`) | Define domains, actual access versions, full storage roles and boundaries | Original Program and StatementGroup view; not a synthesized program |
| Proof (`proofs.py`, certificate modules) | Derive phase cap, budget, finite bound and valid scope; optional continuous equality geometry | ProofSelection; no schedule, no residency claim, no fit search |
| Geometry (`tiling.py`) | Specialize candidate equality shapes at S, record extent regime, propose integer sides | TileSeed references its exact ProofCandidate; never edits it. Adapter implemented for supported single-statement and per-stage group/ordered coordinate boxes |
| Physical tile proposal (B1, initial policy) | Choose per-statement free-axis box, stream/order-preserving cuts, local supply, and keep/spill choices; use geometry as hints, consider degree/extent constraints and shrink/alternative shapes | Candidate tile policies with provenance, clipping, intended residency, and requested permissions; distinguish analytic sufficient fit from measured peak |
| Schedule lowering (`tile_schedules.py`, legacy `schedules.py`) | Instantiate policy over original full domains and preserve values across group boundaries | Whole-program Order / trace; existing BoxOrder and BoxSequence are starting points, not dependencies of the proof |
| Validation and selection (`replay.py`, schedule evaluation) | Independently check update versions, completeness, permissions, peak, reads/writes and (on finite controls) numerical result | Validated upper bound; NoFit only describes searched family, Infeasible requires a witness |
| Parallel partition (B2/B3, later) | Assign iteration domains and storage ownership to ranks; choose outer grid, reduce and redistribute; then request physical local tiles at each rank's S | Explicit partition and collective plan; separate local I/O, aggregate and max-per-rank sends; replay/rank validation before tightness claim |

The dependency arrows are one-way in the new path. Proof engines
may derive the most general analytical equality shapes they can
certify; geometry may use **all applicable candidates**, not only
the winner of the finite-bound comparison. A proof can have no
equality shape, or provide only bounds on cardinalities for a
subgroup. A useful schedule may come from a weaker certificate or
a hand-proposed geometry. Future conditional sources need explicit
premise checking, never promotion to unconditional proofs.

The [einsum frontend](einsum-front-end.md) now builds arbitrary-rank
contraction declarations and supplies these proof and geometry records.
The initial planner takes a ProofSelection and uses its seeds plus
incidence-bundle and axis-balanced candidates. It does not require a
particular proof type. See [physical streamed tiles](streamed-tiles.md)
for its resident-word proof, lowering and asymptotic tests. Use full or clipped edge
tiles, record support and imports/exports against the original SDG.
Boundary traffic depends on the actual plan: retain, send, spill or
recreate values under a checked permission. A counted subgraph is
not necessarily a schedule fusion. Overlapping proof groups give
alternative bounds, not disjoint execution partitions.

## Why X and S must remain distinct

For fresh GEMM the cover gives F(X)=(X/3)^(3/2), X0=3S and continuous
equality sides sqrt(S). To stream k with a rectangular C block and
all A and B strips resident, a sufficient footprint is

    b_i*b_j + b_i + b_j <= S.

At S=16, the equality sides (4,4,4) are valid phase geometry, but
the full-strip footprint is 24. The existing BoxOrder with 4x4 free
sides, with its actual lifetime lowering rather than all-strip
reservation, reaches peak 21 on the 8x8x3 control. This is also too
large. A 3x3 box replays inside 16. The analytical lower bound has
not changed, and the 4x4 shape is not proven impossible under every
possible lowering by this one miss. Similarly at S=16 and k extent=3
the geometry adapter records that k was clipped to 3; it does not
claim that the clipped box realizes equality in the extent envelope.

## First adapter and verification

    from deinsum import analyze_certified, gemm, propose_tile_seeds
    analysis = analyze_certified(gemm(8, 8, 3), 16)
    seed, = propose_tile_seeds(analysis)
    assert seed.sides == (("i", 4), ("j", 4), ("k", 3))
    assert seed.extent_adjustments == ("k",)

The original exact expressions are retained in seed.source.proof.tile.
Integer sides are found by comparisons of integer powers against the
exact rational radicand, not approximate floating-point rounding.
Reduction sides are hints only; the adapter creates no BoxOrder.
No seed for an incidence forest or a sweep yet, even if its bound is
strong. An empty tuple is not an infeasibility result.

Run `python -m unittest tests.test_tiling`: tests retain a geometry
even when the finite count does not improve the floor, independently
measure an over-capacity hint, replay a smaller legal box and compare
its traffic to the same proof's lower bound. They also check exact
nonintegral rounding, extent clipping and missing geometry.

## Migration order

1. Keep legacy `analyze_io` behavior (`_tile_order` currently turns
   DaCe-compatible reference geometry directly into a BoxOrder hint).
   Add the new path in isolation and preserve old reference comparisons.
2. Complete version-aware SDG and proof work (A9), then add generic
   tile footprint/policy and legal B1 lowering (fresh rectangular
   stages and contiguous reduction blocks now implemented); next
   partial accumulators, fusion and generic dependencies of multiwriter
   and stencil controls. The Cholesky panel-pair witness is not a
   generic planner rule. Compare with exhaustive tiny cases and the exact lower
   bound under the same contract; report upper/lower gap, not optimality
   by construction. Consolidate legacy adapter only after parity.
3. Develop outer decomposition separately. For memory-independent
   partitioning choose outer grid via total work and p; for
   memory-dependent partitioning enforce per-rank storage S.
   Neither outer rank domain nor phase budget X is the physical inner
   tile. Pass rank-local declaration/domain and the communication
   contract through planning; compare independent versus joint grids
   including inter-group redistribution and reductions. Do not
   imply communication optimality from sequential I/O optimality.

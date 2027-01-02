# A9: distinguish statement identity, storage and an address version

**Next milestone, 2027-01-02.** The group boundary work does not
enable multiple writers. Do not extend a proof rule by assuming that
an external mutable value is a fresh or immutable face. Keep the old
Program API and tests until the replacement declaration/value-source
interface supports the same independent checks. This ticket specifies
the first slice, not a completed implementation.

## Why the model needs to change

Currently Program keys `statements` by `Statement.output.name` and
rejects a duplicate writer (model.py, constructor). Point.statement
thus implicitly names a storage array and producer(word, step) can
use a single reduction chain. SDG edges also use storage names as
statement vertices. Neither renaming two writes to different arrays
nor introducing a mandatory copy is a neutral transformation:
separate logical values do not imply separate physical addresses
or slow-memory stores. LU's panel division and update share A, and
must interleave in k, not run as two complete statement passes.

Proposed model seam (settle names in implementation):
- Statement IDs distinct from output arrays, with old unique-writer
  declarations retaining their existing shorthand IDs.
- A declarative reference order (domain + common outer loop positions
  + intra-iteration stage). This identifies value producers without
  constraining all legal topological schedules to that reference order.
- A logical version keyed by (storage address, producer update),
  including initial-value identity; determine accumulator predecessor
  and most recent source write in reference order for each access.
  Keep physical residency/storage identity separately. WAW/WAR
  hazards for physical overwrites must be enforced in native replay;
  a separate vertex-level pebbling contract can retain several
  versions but must count them and check their source edges.
- A finite reference enumerator first, independently verified against
  handwritten loops; symbolic last-writer and region/image analysis
  later behind the same queries so proof and planning do not depend
  on materializing all updates. Do not pass the multiwriter
  representation through current single-writer certificates as though
  it were a Program with renamed fresh arrays.
- SDG groups must carry statement IDs and versioned access roles, not
  just writer-array names. Keep initial/final compulsory storage
  accounting once per actual address. Recompute permissions and proof
  premises must attach to the appropriate version or chain and survive
  grouping; final requested versions are not automatically every
  value ever written to an output array.

## First control: sequential writers in statement order

Use scaling plus GEMM: S0 writes C[i,j] = beta*C[i,j], then S1
accumulates alpha*A[i,k]*B[k,j] into the same C[i,j] for each k.
W0=I*J, W1=I*J*K. For beta != 0 with the declared input read, the
compulsory ledger contains exactly I*K+K*J+2*I*J words for the dense
case, not a fictional intermediate store and load. Each S1 first
step consumes its own S0 version, subsequent steps consume previous
S1 version. An independent exact numeric loop should verify output
and the source edges, then compare legal physical replay and
illegal early overwrites. Accept no phase-cap improvement until
the proof names the correct version role and marking argument.

## Follow-on: interleaved factorization stages

- Unpivoted full LU, Kwasniewski et al. 2020 §6: for each k,
  S1 divides A[i,k] by A[k,k] (i>k), S2 updates the full trailing
  square A[i,j] (i,j>k). Exact W1=N(N-1)/2 and
  W2=N(N-1)(2N-1)/6. At N=4 these are 6 and 14; verify the diagonal
  updates rather than copying the reference paper's lower-order
  off-diagonal polynomial. Use inputs with nonzero pivots, compare
  exact rational results and reconstruction. Distinguish native
  physical from vertex-level replay, sequential traffic from
  per-rank communication in the 2020 paper.
- Right-looking Cholesky: for each k, normalize A[k,k] by sqrt,
  divide column below it, update the lower trailing triangle.
  At N=4 there are 4 square roots, 6 divisions, 10 updates.
  Compare with a known L*L^T with positive diagonal and a small
  exact result. Keep the existing shared-factor sqrt(2) discrepancy
  open until this full version/phase argument is reproduced.
- Full source SYRK/SYMM/TRMM: include initial scaling and in-place
  order when appropriate rather than identifying reduced variants
  with complete kernels.

## Acceptance gates

1. A new ordered-writer declaration (initially a finite prototype)
   distinguishes IDs, physical addresses and produced versions, with
   one independent source/dependency/value oracle. An old declaration
   maps to the same sources; no silently changed reduction order.
2. Scaling+GEMM passes, including boundary groups; compulsory count,
   source edges and rejection of stale reads or live overwrite are
   checked. Explicitly record unsupported proof families.
3. Only then generalize reference order and physical replay to
   interleaved stages. Keep vertex-level recomputation as a separate
   contract rather than changing native behavior by accident.
4. Reproduce the 2020 LU access/reuse argument and finite marking
   corrections, then study Cholesky and triangular SYRK under exact
   domains. No result inferred from merely matching a cubic term.

See [recomputation contracts and LU](../../../papers/notes/recomputation-contracts.md)
and [tiling architecture](../../../papers/notes/tiling-architecture.md).
B1 consumes this declaration/version interface after it is stable;
it does not introduce a second, incompatible dependency model.


## Implementation checkpoint

- Gate 1: OrderedProgram and VersionLedger, with original uniquely
  named source graph parity, ordered multiwriter source boundaries,
  exact symbolic stage volume, diagonal access support.
- Gate 2: scaling plus GEMM numeric/dependence/replay checks, without
  artificial storage between operators.
- Gate 3 (strict physical part): common outer prefix, full right-looking
  LU/Cholesky and independently checked rational factorization.
- Gate 4 (strict sequential part): symbolic all-writer terminality and
  shared role phase counts; LU leading term matches, Cholesky remains
  weaker. See the [derivation](../../../papers/notes/ordered-writers.md).
  The 2020 reuse lemma, arbitrary repeated CDAG vertices and per-rank
  communication are still open.

Validation: 678 fast tests passed; 24 focused ordered/symbolic tests
passed (overlap with fast). Supplemental algebraic comparisons preserve
8 row matches, 2 known weaker bounds and 0 unexpected differences.
The extended tier was not rerun. No search optimizer changed.
Next: explicit [vertex-level recomputation contract](13-vertex-recomputation.md).

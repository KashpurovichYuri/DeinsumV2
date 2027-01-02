# SOAP core: architecture and validation review

Review baseline: `49640bb` (end of the first A6 pilot). The priority
is a general certified SOAP engine before RI-TK or additional
chemistry-specific work. No wholesale package rewrite is warranted.

## Architecture: preserve the good separations, consolidate prototypes

| Layer | Current code and responsibility | Next checkpoint |
|---|---|---|
| Declaration and versions | `model.py`, `_domain_rules.py`, `_domain_count.py`, `_domain_image.py`, `graphs.py` | Shared ordered/affine/version representation; keep exact domain cardinality and explicit refusal, not a new Program per kernel |
| Mathematical proof rules | `covers.py`, `projections.py`, `symbolic.py`, `extents.py`, `version_projections.py`, `space_time.py`, `joint_products.py` | Derive candidate certificates from structural premises; generalize the affine and joint graph cases |
| Algebra and optimization | `_phase_algebra.py`, `solvers.py`, `bounds.py` | One exact cap/intensity and phase-count algebra; proposals through solver seam, certified independently |
| Proof selection | `proofs.py`, `_group_proofs.py`, legacy `analyze.py` | Typed proof/result contract implemented for native candidates; next extract sound SDG subgraphs and eventually unify legacy presentation |
| Construction and execution | `schedules.py`, `replay.py`, `sweep_replay.py`, `exact.py` | Independent legality/peak/cost check; separate search family and proven optimum |
| Presentation and experiments | Report text, CLI, notes, kernel constructors, upstream harness | Render structured results, not reinterpret proofs; separate reproduction of the pin |

The architecture has useful existing seams: one declaration, exact
cover certification, graph queries, independent replay, exact small
searches, optional external solver. Keep them. Risks are concentrated
in `model.py` (~1992 lines), `analyze.py` (~1481) and `schedules.py`
(~991), and in the newer dedicated analyzers that return different
result types or exceptions. Large modules are not defects by line
count alone; inspect their responsibilities. In particular `analyze.py`
mixes group inference, upstream reference construction, finite proof
selection, tile proposals and prose rendering. Do not import the
native certificate analysis into that monolith by adding more
kernel-specific branches.

First small change: share exact algebra in `_phase_algebra.py` rather
than importing helpers from the single-fresh-statement analyzer.
Preserve public imports and fix root/exponent denominator handling.
No proof coverage changes from that refactor.

Next **spec before implementation** (items 1–2 now have a proof-only implementation; see [selection](proof-selection.md). The existing report remains unchanged):

1. Define a common typed candidate/certificate result (with explicit
   contract and distinct reasons for unsupported or infeasible).
   A certificate must bind the declaration, state its charged union
   and work, and check its own structural premises. Store a finite
   bound separately from a continuous reference and optional tile.
   Never select a conditional bound for an unconditional analysis.
2. Adapt existing fresh/extent, in-place, stencil and short-joint
   rules through that seam. The stencil's boundary correction is
   not a monomial coefficient; the common result must preserve it.
   The current APIs remain compatibility wrappers until equivalence
   is tested. Keep finite proof selection separate from schedule search.
3. Extend SDG candidate groups and supply classes (the [product forest](recursive-supply.md) now handles recursive matrix-product supply) to handle reducing
   intermediates, mixed loaded/made values and recomputation. Derive
   bounds that cover all relevant splits of a common budget. No
   artificial creation mark may be globally subtracted once if an
   intermediate is allowed to be recreated.
4. Extend affine maps and multi-writer version semantics through
   the shared declaration. Only when the proof-selection contract is
   stable, separate presentation from `analyze.py`, then move
   construction logic out by responsibility where it helps.

## Test audit: runtime rather than raw count

On the reviewed working tree a full timed run executed 644 tests in
285.943 s, all passing. At the subsequent algebra revision discovery
collected 645 cases, including 187 doctest cases and 458 ordinary
unittest cases (a doctest case may itself contain several examples).
The top seven measured tests (about 226 s, or 79% of the run) were
schedule search/integration or exhaustive checks:

| Test family | Measured time |
|---|---:|
| Box both members instead of one | 121.819 s |
| CLI examples | 31.979 s |
| Preserve cheaper outer partition | 24.264 s |
| Derived box and published traffic | 16.474 s |
| Exhaustive MTTKRP threshold | 14.276 s |
| Connected group schedule family | 9.554 s |
| Report counts before/after candidates | 7.454 s |

Timing is a local observation, not a performance guarantee. The other
~637 tests cost roughly a minute. Independent replay, tiny exhaustive
searches, solver rejection/certification, exact algebraic checks and
source ledger checks establish different properties; retain them,
rather than remove by test count. Consolidate duplicated cases into
subtests, as for the Cholesky panel, and extend existing cases rather
than add one module per specific coefficient. Keep numerics independent
of the code that derived the bound.

The seven costly checks are explicitly marked extended. Run from the
root after installing the package:

```sh
python -m tests.run fast
python -m tests.run extended
python -m tests.run full
python -m unittest discover -s tests
```

The first two tiers are disjoint and their union is full; normal
discovery has no skips from markers. After the refactor the fast tier
ran all 638 cases in 58.745 s; seven extended cases were selected
by discovery. The last complete timed run preceded the algebra/tier
refactor (no schedule search changes); the current extended tier has
not been rerun as a separate run. Full and extended runs remain
required before a release or a change to schedule search/selection.
Use `--count` to inspect selected cases without executing them.

After recursive supply and proof-only selection, the fast tier ran
655 cases in 69.767 s, all passing; discovery still selected seven
extended cases. The final full suite has not been rerun as a whole.
The symbolic Table 2 comparison retained eight algebraic matches on
declared models, two known weaker bounds and zero unexpected
differences. The count increase comes from independent lineage and
radical-rounding checks, selection/refusal cases and executable
examples, not copies of each kernel coefficient.

An old 50 ms test occasionally failed despite correct work counts.
It now checks huge domains against independent closed forms and
forbids point enumeration, instead of asserting wall time on arbitrary
hosts. [The timing benchmark](../../benchmarks/ruled_domains.py) keeps
actual measurements separately. Other old wall-clock thresholds
are still present; migrate further ones only when a meaningful
structural invariant and a benchmark replace them. Do not disguise
a regression by increasing a threshold.

## Engine acceptance before RI-TK

A general engine needs representative coverage, not the entire
PolyBench list: fresh contractions including shared operands;
rectangular/ordered/affine/translated accesses with boundary sizes;
in-place and repeated/multi-writer versions; multiple statements
with forks, chains, shared outputs/inputs and reducing intermediates;
mixed supply and recomputation under named contracts. Use GEMM,
triangular SYRK, LU/Cholesky, a stencil and convolution, 2MM/3MM,
fusion and MTTKRP/Deinsum chain as controls. Each accepted case needs
an independently checkable proof and a replayed witness where a
schedule is claimed; each unsupported case needs an explicit reason.
Compare published coefficients and pins with scope/units and
asymptotic regimes. RI-TK is a deferred application after these
fundamentals; no RI-specific special casing is needed now.

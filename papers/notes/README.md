# Research notes and reproducible evidence

Start here rather than reading this directory chronologically. The
[capability matrix](capabilities.md) is the current scope summary;
the [engine plan](../../.scratch/plans/soap-engine.md) is the task list.
Older derivations and review records remain useful evidence but do
not override the latest scope statements. Keep existing paths stable
because other notes, tests, the README and external links refer to them.

## 1. SOAP theory and methodology

| Note | Role |
|---|---|
| [SOAP single-statement restatement](soap-restatement.md) | Paper reading, assumptions, differences between models |
| [SOAP multi-statement restatement](soap-restatement-s6.md) | Section 6, open Theorem 1 obligations and comparison with the pin |
| [Symbolic single-statement certificate](symbolic-a4.md) | Exact work, cover, intensity, finite bound |
| [Extent-aware envelope](extent-envelope.md) | Active size regimes and exact comparisons |
| [Certified covers](certified-covers.tex) · [PDF](certified-covers.pdf) | LP proof and solver boundary |
| [Recomputation](recomputation.tex) · [PDF](recomputation.pdf) | Execution contract and independent checks |

## 2. Projection and joint proofs

| Note | Status / scope |
|---|---|
| [Jacobi space–time](jacobi-space-time.md) | Proven bulk lower bound for supported 1D stencil with finite correction |
| [In-place version roles](version-projections.md) | Proven sufficient rule; reduced LU and shared-factor bounds |
| [Shared-factor coefficient discrepancy](shared-factor-gap.md) | SYRK full scaled model; historical Cholesky local cap and new full witness; original access-method probe and open end-to-end capture |
| [Cholesky panel-pair schedule](cholesky-panel-pairs.md) | Complete-factorization matching native leading terms on a growth family; pin reconciliation open |
| [Pair-affine projections](affine-projections.md) | Proven image/fiber primitive; full declaration integration open |
| [Joint product paths](joint-products.md) | Original short path shared cap under compute-once |
| [Selected lineages and mixed supply](joint-mixed-supply.md) | Original shallow 2MM/fork under native recomputation |
| [Recursive supply](recursive-supply.md) | General incidence-forest cap and exact depth-dependent local classes under native recomputation |
| [Proof selection](proof-selection.md) | Unified native proof-only finite selection and explicit structural refusals |
| [Recomputation contracts and LU](recomputation-contracts.md) | Version-level scope, fixed-CDAG SYRK, separate 2020 LU reference and open full factorization |
| [Ordered writers and full factorization](ordered-writers.md) | Version graph, strict replay, full LU/Cholesky stage volumes and cross-writer terminal-role proof |
| [Fixed-CDAG vertex proofs](vertex-projections.md) | Repeated-version replay, actual selected final lineages, address-union and first-terminal phase caps; LU coefficient under vertex repeats |
| [Einsum frontend](einsum-front-end.md) | Explicit contraction-path declarations, proof selection and per-stage geometry |
| [Tile and schedule architecture](tiling-architecture.md) | Proof-to-geometry-to-plan boundary, inner vs outer tiles and independent replay |
| [Physical streamed tiles](streamed-tiles.md) | Executable fresh-stage policies, exact traffic and matching leading GEMM/bundled-product terms |

## 3. Paper controls and numerical evidence

| Material | Purpose |
|---|---|
| [Table 2 review](soap-table2.md) | Source census, original review findings, printed targets and links to current proofs |
| [Loop ledger](table2_rows.py) · [Symbolic comparison](table2_symbolic.py) | Independent declaration and exact coefficient checks |
| [SYRK affine-line schedule](syrk_affine_plane.py) | Whole-program witness for the shared-factor discrepancy |
| [Shared factor symbolic checks](shared_factor_symbolic_checks.py) | Optional SymPy independent algebra and limit checks |
| [GEMM](gemm.tex) · [PDF](gemm.pdf) · [views](gemm-views.pdf) · [script](gemm_figure.py) | Control derivations and executable figures |
| [Fusion](fusion.tex) · [PDF](fusion.pdf) · [SDG](fusion-sdg.pdf) · [script](fusion_figure.py) | Reuse and recomputation controls |
| [MTTKRP](mttkrp.tex) · [PDF](mttkrp.pdf) · [graph](mttkrp-graph.pdf) · [script](mttkrp_figure.py) | Higher-rank contraction control |

## 4. Exploratory scripts and validation

- [Control declarations](control_declarations.py) and
  [random declarations](random_declarations.py): shared control inputs.
- [Sequential controls](sequential_controls.py),
  [product projections](product_projections.py),
  [report census](report_census.py),
  [strongest budget](strongest_budget.py) and
  [capacities above the floor](capacities_above_the_floor.py):
  exploratory counts, not a new execution contract.
- [Pinned upstream reproduction](../../repro/upstream-soap/README.md):
  captures and the independent open solver adapter.
- [Architecture and validation review](architecture-validation.md):
  code layering, cost of tests and next refactoring gates.

## Note convention

Every new proof note states the source section/equation, the exact
declaration and execution contract, the counted work and charged
words, the finite bound (if any), the asymptotic growth regime, the
verification command, and known gaps. Label a numerical witness,
a lower bound, an attaining schedule, and a paper comparison
separately. Preserve historical context with dates or pinned commits;
update the current capability matrix when evidence changes, not
the paper's printed target. Keep one canonical derivation per proof
and link to it from the review rather than duplicating it.

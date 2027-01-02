# Current proof scope (A3–A6)

The result is a lower bound for the stated sequential scalar-word model,
not a schedule, an MPI communication measurement, or a proof of source
equivalence. Check a continuous term only in its unsaturated growth
regime; specialize finite certificates separately. Independent loop
checks cover 21 declarations, not 21 paper coefficients.

| Feature | Certified result | Boundary of applicability |
|---|---|---|
| Declaration/ledger | Work, accessed words, ordered versions, initial/final identity; source fork vs chain | [OrderedProgram](ordered-writers.md) supports independent writer IDs, common outer prefix, diagonal accesses and finite source oracle; symbolic last-writer queries for general domains open |
| Fresh symbolic product | Coordinate covers, exact domain polynomials, continuous cap and finite count | One fresh unshifted statement, arbitrary rank and operand count; exact incidence-column compression; no general affine or in-place proof in this API |
| Extent envelope | Augmented exact rational vertex caps, comparisons and finite specialization | Supported finite cover family, not an exact arbitrary nonlinear tile optimizer |
| 1D Jacobi | Two sweeps, fixed boundaries, arbitrary bulk phase cap, finite boundary/last-phase correction | 2NT/S is bulk leading term in S/N -> 0, NT >> S²; strict physical replay only; optimal temporal schedule open |
| In-place factor roles | Final-version test, disjointness, marked finite proof; LU matches | Unshifted coordinate pairs and sufficient order test; full 2020 two-stage LU and right-looking Cholesky now supported by separate strict multiwriter proof; general affine finality and nonterminal vertex-repeat role separation open |
| Fixed-CDAG vertex repeats | [Address-union proof](vertex-projections.md), actual occurrence replay, distinct versions in distinct slots, selected final lineages | Initial-backed factors and prior-consuming writers; first-terminal marks recover strict LU and Cholesky coefficients under repeats; nonterminal roles have weaker union caps; multiwriter group supply open |
| Einsum frontend | [Explicit dense expressions](einsum-front-end.md), binary paths, optional opt_einsum search, SDG declarations | Path optimization by arithmetic only; distinct operand storage, no broadcast/ellipsis/diagonal extraction; no I/O-optimal path claim |
| Shared factor roles | Reflected strict half; weaker Cholesky and triangular SYRK | Separate [gap study](shared-factor-gap.md): Full SYRK and full Cholesky have whole-schedule asymptotic matches of native lower/upper bounds along specified growth families. Original dominator method probe verified on explicit access records; full SDFG capture open |
| Pair-affine image | Exact rectangular image and maximum fiber; bounds on arbitrary subsets | Not yet an Access; convolution phase cap not established |
| Joint product forests | [Recursive supply](recursive-supply.md): common cap, recursive depth-dependent finite classes and 2W/sqrt(S) long-reduction term even with native intermediate recomputation | Fresh rectangular coordinate products, acyclic statement/storage incidence, explicit subgroup views; arbitrary bundles of axes (including batch and empty reductions); cycles, non-half-covered/n-ary forests, vertex replay and general Theorem 1 open |
| Proof selection | [analyze_certified](proof-selection.md): strongest applicable finite candidate, provenance, refusals and capacity witness | Native rules, strict ordered versions and fixed-CDAG vertex proofs; default singleton groups plus whole-declaration native rules; connected subgroup forests on request, with expanded/protected imports; unsupported general group combinations |
| Replay and tiles | [Separate tile seeds](tiling-architecture.md), independent finite scalar replay and existing schedule families | [Physical streamed tiles](streamed-tiles.md) for fresh rectangular stages, independently checked full/intermediate and block sizes, contiguous reduction blocking, peak and traffic; matching leading GEMM/bundled-product regime and correct direct-chain order in a short-inner-axis regime. Ordered/in-place, dependencies, fusion and general attaining schedules open |
| Parallel Deinsum | Roadmap and pinned references | Grid ownership, collective traffic, redistribution, virtual ranks and MPI validation still ahead |

## Independent comparison

Run `python papers/notes/table2_rows.py` and
`python papers/notes/table2_symbolic.py` after package installation.
The latter reports eight algebraic matches on declared models:
GEMM (corrected printed exponent), square SYRK, dense SYMM, fresh TRMM,
Jacobi-1D, reduced LU and reduced 2MM/3MM with native recomputation in the long-reduction regime (also compute-once). The three
transformed controls do not prove the source variants. It reports two
known weaker bounds separately (Cholesky and triangular SYRK),
rather than accepting them as paper matches. Supplemental full
scaling+GEMM, two-stage LU and right-looking Cholesky now reproduce
the first two leading terms and the same weaker Cholesky constant
under the strict physical ordered-version contract. These are not
three additional Table 2 rows.

## Solvers and evidence

The existing default exact cover proposer enumerates rational vertices
of a small LP, compressing identical incidence columns exactly before
propagating a dual certificate back to the original axes. SciPy HiGHS is an optional proposal adapter; a rational
primal/dual certificate is checked independently. The cap arithmetic,
volumes and comparisons use exact standard-library rational algebra.
The einsum frontend optionally uses opt_einsum for the arithmetic path, separate from proof solvers. The new proofs use closed-form inequalities and the finite integer
phase optimizer, not numeric fitting. SymPy may assist with symbolic
manipulation/independent derivation; SciPy and CVXPY are appropriate
future proposal tools for suitable constrained optimization classes.
No generic nonlinear optimizer is implemented, and a numerical
candidate or local optimum is not an upper-bound certificate.

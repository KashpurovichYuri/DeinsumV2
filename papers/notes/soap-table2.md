# SOAP Table 2 and the path to Deinsum

Review of [DeinsumV2 at 126c759](https://github.com/KashpurovichYuri/DeinsumV2/tree/126c759f10922c164993a7a32c9dae03b541c99c), including the [two latest changes to the controls and their checks](https://github.com/KashpurovichYuri/DeinsumV2/compare/ebd12f9ef5c4ce891a12b8a53fb8eba8819a4842...126c759f10922c164993a7a32c9dae03b541c99c).

**Recommendation.** Finish the source checks in [13/06](../../.scratch/tickets/13-domains-and-accesses/06-declare-the-rows-and-document.md), then implement the one-statement symbolic result (A4) before using it in the full graph analysis. A small 2MM derivation can proceed alongside A4. The two tasks share a requirement to state which updates a phase can count.

[Findings](#review-findings) · [Symbolic worksheet](#derive-three-continuous-terms) · [Table 2 targets](#table-2-targets) · [DaCe](#what-to-take-from-dace) · [Plan](#proposed-work-and-acceptance-checks)

> A3/A4 follow-up: the source graph and independent ledger are corrected,
> and dedicated certificate APIs now derive eight algebraic matches on declared models. See [current scope](capabilities.md).
> See [the new certificate and proof](symbolic-a4.md) for current results and
> limitations. Findings below retain the original review context.

> Later follow-up: see [the shared-factor discrepancy study](shared-factor-gap.md)
> for a complete asymptotic SYRK schedule in the reduced ordered model and
> the narrower Cholesky phase observation. No full source equivalence is claimed.
> **2027-01-02:** [ordered writer certificates](ordered-writers.md) now
> add complete two-stage right-looking LU, scaled GEMM and three-stage
> right-looking Cholesky as supplemental strict physical controls of
> the existing rows. The first two coefficients match; the weaker
> Cholesky constant remains. These are not extra row matches or a
> vertex-recomputation/parallel proof.

## Review findings

### Standards

**Keep the separation between proof and execution.** [Covers](../../src/deinsum/covers.py) check exact rational weights even when a numerical solver proposed them. [Replay](../../src/deinsum/replay.py) checks a trace independently of the constructor. Tiny exhaustive searches and version queries give useful counterexamples. These are strong foundations for checking a symbolic solver.

**Strengthen the independent checks.** The [loop comparison](table2_rows.py) checks 20 declarations, including variants. In `compare`, the decision to add an implicit accumulator read comes from the statement being checked. An initial word alone does not distinguish a free zero from an input value. Changing a fresh GEMM of size 2×3×4 to update `C` in place changes compulsory traffic from 26 to 32 words yet the loop comparison alone still accepts it. Supply the expected read mode and initial source independently. Test both an extra point and a missing point. An out-of-domain point currently reaches `words` after a difference was recorded. Count all differences before truncating the display to five.

**Preserve a stable result for experiments.** [Report](../../src/deinsum/analyze.py) deliberately changes the public claim on exhaustion of the schedule family. Store `bounds`, the execution rule, feasibility evidence and the measured schedule separately. Use the [band regression](../../tests/test_analyze.py) to keep the distinction visible. A `NoFit` result is evidence about a finite search family.

### Specification and evidence

**The leading risk is a changed program.** Check 3MM below before using it to validate multi-statement analysis. Square SYRK, dense SYMM and fresh-output TRMM also need distinct labels. The two triangular SYMM accumulations each do $NM(M-1)/2$ updates. Their contribution is leading order. Replacing them with one dense product changes which addresses are read. The [pinned TRMM](https://github.com/MatthiasJReisinger/PolyBenchC-4.2.1/blob/3e872547cef7e5c9909422ef1e6af03cf4e56072/linear-algebra/blas/trmm/trmm.c) uses `B[i,j] += A[k,i]*B[k,j]` for `k > i`. Future rows supply their old values. State the transformation needed to use the package's different TRMM.

**Correct the Cholesky description before deriving its bound.** The implementation of `cholesky` is the off-diagonal dot product, while [spec 13](../../.scratch/specs/13-domains-and-accesses.md) also describes the older right-looking control. For `0 < k < j < i` the last updates read by `A[i,k]` and `A[j,k]` are `(i,k,k−1)` and `(j,k,k−1)`. The `j−1` in the [docstring](../../src/deinsum/kernels/controls.py) is inconsistent with the domain. For $N\ge3$ the initial reads number $N(N-1)/2$ and stores $(N-1)(N-2)/2$. The total is $(N-1)^2$. At $N=5$ replay gives 10 reads and 6 writes. Below 3 this reduced nest is empty. A complete factorization also needs divisions interleaved with later reads.

**Separate a missing bound from a small bound.** [Group analysis](../../src/deinsum/analyze.py) currently withholds phase counts for offsets, operand counts other than two, ruled domains, in-place updates and same-statement reads. A group may still have a continuous `soap_reference`. Check the certificate and its scope before interpreting that value. In particular, LU at $N=5,S=17$ has a floor of 40 attained by statement order. This says nothing about the coefficient of $N^3/\sqrt S$ in a small-memory regime.

### Check the 3MM graph

[PolyBench/C](https://github.com/MatthiasJReisinger/PolyBenchC-4.2.1/blob/3e872547cef7e5c9909422ef1e6af03cf4e56072/linear-algebra/kernels/3mm/3mm.c#L83-L108) and [DaCe](https://github.com/spcl/dace/blob/7688e07e522aaeeae91d216bd856d3fcfa2b9a97/tests/polybench/3mm.py#L77-L101) both form two independent products. The original declaration and its loop check both implemented the left-associated path. The new source builder separates the graphs. In the package's notation $(i,j,k,l,m)=(N_I,N_K,N_J,N_M,N_L)$.

| Graph | Work | At 2×3×2×4×3 |
|---|---|---|
| `X=AB`, `Y=XD`, `C=YE` | $ijk+ikl+ilm$ | $12+16+24=52$ |
| `X=AB`, `Y=DE`, `C=XY` | $ijk+klm+ikm$ | $12+24+12=48$ |

Both simplify to $3N^3$ at equal sizes. Their dependencies, intermediate shapes and legal schedules differ. The source graph is now declared by `polybench_three_mm`.

```python
from deinsum import polybench_three_mm, replay, three_mm, trace_in_statement_order

fork = polybench_three_mm(2, 3, 2, 4, 3)
assert three_mm(2, 3, 2, 4, 3).work == 52
assert [fork.work_of(t) for t in ("X", "Y", "C")] == [12, 24, 12]
run = replay(fork, None, 21, trace_in_statement_order(fork), recomputation=False)
assert (run.updates, run.reads, run.writes, run.peak) == (48, 32, 6, 21)
```

### Finite checks at fixed capacities

These are native `analyze_io(p, S, recomputation=rule).bounds.lower_bound` values in words before schedule selection. “Default” permits intermediate recomputation. “Once” forbids it. Neither permits changing the reduction order. Reproduce the cases with [the control tests](../../tests/test_controls.py) and the [README examples](../../README.md).

| Declaration | S | Compulsory | Default | Once |
|---|---:|---:|---:|---:|
| `gemm(8,8,8)` | 8 | 192 | 374 | 374 |
| `two_mm(2,3,5,7)` | 3 | 70 | 70 | 92 |
| `three_mm(2,3,4,5,7)` (chain) | 3 | 87 | 87 | 92 |
| `syrk(5,3)` (square) | 3 | 24 | 25 | 25 |
| `symm(3,2)` (dense) | 3 | 21 | 24 | 24 |
| `trmm(4,3)` | 8 | 34 | 34 | 34 |
| `lu(5)` | 17 | 40 | 40 | 40 |
| `cholesky(5)` | 8 | 16 | 16 | 16 |
| `example_one(5,3)` | 8 | 12 | 12 | 12 |
| `deinsum_chain(5,3,2,7,11)` | 4 | 197 | 197 | 349 |
| `ri_tk(2,3,5,7)` | 3 | 124 | 124 | 270 |

## Derive three continuous terms

For a rectangular single statement, let $V$ be its total number of updates. In [SOAP §4.5, (8)–(9)](https://doi.org/10.1145/3409964.3461796), $X>S$ is the partition budget, $\chi(X)$ bounds work and $\rho$ bounds updates per word. For the supported monomial case, take the positive cover weights $w_t$ after combining accesses to the same tensor, and $\alpha=\sum_t w_t>1$. The package's continuous cap gives

$$
\chi(X)=\prod_t (w_t X/\alpha)^{w_t},\qquad
X_0=\frac{\alpha S}{\alpha-1},\qquad
\rho=\frac{\chi(X_0)}{X_0-S},\qquad Q_{\mathrm{lead}}=\frac{V}{\rho}.
$$

For GEMM, $ij+ik+jk\le X$ implies $ijk\le(X/3)^{3/2}$ by AM–GM, with equal sides at the continuous optimum. Thus $X_0=3S$, $\rho=\sqrt S/2$ and $Q_{\mathrm{lead}}=2IJK/\sqrt S$. This interior solution assumes all three dimensions can accommodate $\sqrt S$. To compare just the leading term for square GEMM take $1\ll S\ll N^2$. The derivation drops finite costs and rounding. In particular, a partition at $X_0$ need not be a schedule that fits in $S$.

**Runnable worksheet.** Run this block from the repository root with the package installed and SymPy available. The small integer extents construct the incidence pattern. The symbolic extents are supplied separately because `Program` still binds integers. The block derives the coefficient from the native cover and checks the expression exactly. It applies only to these dense controls, with one reduction and a fresh output.

```python
import sympy as sp
from deinsum import gemm, optimal_cover, symm, syrk

I, J, K, M, N, S = sp.symbols("I J K M N S", positive=True)
for p, dims, target in [
    (gemm(2, 3, 5), (I, J, K), 2*I*J*K/sp.sqrt(S)),
    (symm(3, 2), (M, N, M), 2*M**2*N/sp.sqrt(S)),
    (syrk(5, 3), (N, N, M), M*N**2/sp.sqrt(S)),
]:
    assert p.axes["C"] == "ijk"
    cover = optimal_cover(p.incidence("C"))
    cap = cover.cap(p.statement("C").accesses)
    alpha = sp.Rational(cap.exponent)
    x0 = sp.simplify(alpha*S/(alpha-1))
    weights = [sp.Rational(w) for w in cap.weights if w]
    chi = sp.prod((w*x0/alpha)**w for w in weights)
    rho = sp.simplify(chi/(x0-S))
    q = sp.simplify(sp.prod(dims)/rho)
    assert sp.simplify(q-target) == 0
    print(weights, x0, rho, q)
```

GEMM and dense SYMM have three weights of $1/2$. Square SYRK reads `A` twice. Its combined weights $(1,1/2)$ double the cap and give $\rho=\sqrt S$. That yields the printed coefficient on this model. The triangular in-place kernel still needs its own argument. A cover certificate for the exponent alone does not establish a sharp constant or an attaining tile.

## Table 2 targets

The terms below come from the **SOAP I/O Bound** column of [Kwasniewski et al., SPAA 2021](https://doi.org/10.1145/3409964.3461796), page 10. They are comparison targets. The separate improvement factor compares to earlier work and is not part of $Q$. The dimension letters follow the paper. In particular, $M$ here can be a matrix extent. $S$ always counts fast-memory words.

The [DaCe fixture](https://github.com/spcl/dace/blob/7688e07e522aaeeae91d216bd856d3fcfa2b9a97/tests/transformations/soap/polybench_results.py) has 29 keys in `polybenchRes`. The adjacent `prevBounds` contains earlier results. The [parameter list](https://github.com/spcl/dace/blob/7688e07e522aaeeae91d216bd856d3fcfa2b9a97/tests/transformations/soap/polybench_results_test.py#L15-L19) selects 27 names for each of two suites. “Listed” means an expected expression and a test parameter exist. “Variants” means more than one expression is accepted. Neither is evidence of a successful execution. A dash in the last column means there is no dedicated control in the native set.

| PolyBench kernel | Printed leading term | DaCe fixture | Native evidence or remaining work |
|---|---|---|---|
| adi | $12N^2T/\sqrt S$ | Missing | — |
| atax | $MN$ | Listed | — |
| bicg | $MN$ | Listed | — |
| cholesky | $N^3/(3\sqrt S)$ | Listed | [Weaker certified bound](version-projections.md), factor overlap |
| correlation | $M^2N/\sqrt S$ | Listed | — |
| covariance | $M^2N/\sqrt S$ | Variants | — |
| deriche | $3HW$ | Variants | — |
| doitgen | $2N_P^2N_QN_R/\sqrt S$ | Listed | — |
| durbin | $3N^2/2$ | Variants | — |
| fdtd2d | $2\sqrt{3}N_XN_YT/\sqrt S$ | Variants | — |
| floyd-warshall | $2N^3/\sqrt S$ | Listed | — |
| gemm | $2N^2/\sqrt S$ | Cubic at equal sizes | [Derivation](#derive-three-continuous-terms), finite counts, replay |
| gemver | $N^2$ | Listed | — |
| gesummv | $2N^2$ | Listed | — |
| gramschmidt | $MN^2/\sqrt S$ | Variants | — |
| heat3d | $6N^3T/\sqrt[3]{S}$ | Listed | — |
| jacobi1d | $2NT/S$ | Both DaCe sweeps declared | [Boundary-corrected coefficient derived](jacobi-space-time.md); strict replay, no attaining tile claim |
| jacobi2d | $4N^2T/\sqrt S$ | Listed | — |
| 2mm | $4N^3/\sqrt S$ | Listed | [Matching joint compute-once coefficient](joint-products.md) |
| 3mm | $6N^3/\sqrt S$ | Listed | [Source fork and separate chain](#check-the-3mm-graph), [joint compute-once coefficient](joint-products.md) |
| lu | $2N^3/(3\sqrt S)$ | Listed | [Matching reduced trailing-update coefficient](version-projections.md) |
| ludcmp | $2N^3/(3\sqrt S)$ | Listed | — |
| mvt | $N^2$ | Listed | — |
| nussinov | $N^3/(3\sqrt S)$ | Variants | — |
| seidel2d | $4N^2T/\sqrt S$ | Listed | — |
| symm | $2M^2N/\sqrt S$ | Variants | Dense coefficient derived; source proof open |
| syr2k | $2MN^2/\sqrt S$ | Fixture only | — |
| syrk | $MN^2/\sqrt S$ | Fixture only | Square coefficient derived; [weaker triangular bound](version-projections.md) |
| trisolv | $N^2/2$ | Listed | — |
| trmm | $M^2N/\sqrt S$ | Listed | Fresh triangle coefficient derived; in-place proof open |

**Discrepancies to keep visible.** With equal matrix extents for GEMM, 2MM and 3MM, 28 of the 29 fixture keys contain an expression equivalent to the printed term. For GEMM the fixture and the [captured solution](../../repro/upstream-soap/observed/gemm-open/summary.md) use $2N_I N_J N_K/\sqrt S$. The printed exponent of two is likely a typo. Preserve it as printed and use the independently derived cubic expression as the mathematical check. For `doitgen` and `heat3d`, use the numerator and cube root above when reconciling [spec 13](../../.scratch/specs/13-domains-and-accesses.md). For `adi`, §7 itself warns that the implied time tiling may violate dependencies.

The eight remaining rows are outside the PolyBench comparison. They require their own source programs, shape assumptions and, for data-dependent accesses, an explicit projection or a documented limitation.

| Application | Printed leading term |
|---|---|
| Direct convolution | $2C_{\rm in}C_{\rm out}H_{\rm out}NW_{\rm out}W_{\rm ker}H_{\rm ker}/\sqrt S$ |
| Softmax | $4BHMN$ |
| MLP | $2N(fc_1fc_2+fc_1\,inp+fc_2\,out)/\sqrt S$ |
| LeNet-5 | $300\sqrt{2}CHNW/\sqrt S$ |
| BERT encoder | $4BHPL(L+2HP)/\sqrt S$ |
| LULESH | $22\,\mathrm{numElem}$ |
| Horizontal diffusion | $2IJK$ |
| Vertical advection | $5IJK$ |

## What to take from DaCe

The [DaCe pin](../../repro/upstream-soap/PIN) is [7688e07](https://github.com/spcl/dace/tree/7688e07e522aaeeae91d216bd856d3fcfa2b9a97/dace/transformation/estimator/soap). It provides three distinct sources of evidence. The test fixtures list accepted strings, the code determines how they can arise, and [six stored captures](../../repro/upstream-soap/observed/) give observations using the project's [open solver](../../repro/upstream-soap/open_solver.py). The latter answers a restricted class of symbolic requests. It is separate from the installed analyzer.

| Stage at the pin | Implication for the native implementation |
|---|---|
| [`SoapStatement.solve`](https://github.com/spcl/dace/blob/7688e07e522aaeeae91d216bd856d3fcfa2b9a97/dace/transformation/estimator/soap/soap.py#L132-L248) computes `Dom_size`, `H_size` and total work `V`, takes several early exits, then rewrites `H_size` as a product of free symbols on the solver path. | Preserve both the original and transformed problem. A zero, constant or free-parameter branch must carry a reason. Check whether the transformed work counts legal updates. |
| [`simplify_dom_size`](https://github.com/spcl/dace/blob/7688e07e522aaeeae91d216bd856d3fcfa2b9a97/dace/transformation/estimator/soap/soap.py#L517-L532) discards negative terms and filters by degree. | Keep a comparison expression separately. Justify the direction of every inequality used for the proof, especially at domain boundaries. |
| [`Solver`](https://github.com/spcl/dace/blob/7688e07e522aaeeae91d216bd856d3fcfa2b9a97/dace/transformation/estimator/soap/solver.py) reads a cache or contacts MATLAB. [`MaxRho.m`](https://github.com/spcl/dace/blob/7688e07e522aaeeae91d216bd856d3fcfa2b9a97/dace/transformation/estimator/soap/matlab/MaxRho.m) solves a KKT system, considers stationary points or limits and orders alternatives at $S=1000$. | Treat solver output as a proposal. Verify feasibility, active constraints, the global bound and the valid parameter range. Keep symbolic results independent of machine-specific samples. |
| [SDG traversal](https://github.com/spcl/dace/blob/7688e07e522aaeeae91d216bd856d3fcfa2b9a97/dace/transformation/estimator/soap/sdg.py#L1209-L1336) prunes groups and sums selected costs. [`compare_st`](https://github.com/spcl/dace/blob/7688e07e522aaeeae91d216bd856d3fcfa2b9a97/dace/transformation/estimator/soap/utils.py#L305-L345) samples $S=10^4$ and sizes $10^5$. | Log exclusions and compare that selection with the subgraphs needed by Theorem 1. A pointwise ranking cannot establish a symbolic dominance relation. |
| [`deinsum.py`](https://github.com/spcl/dace/blob/7688e07e522aaeeae91d216bd856d3fcfa2b9a97/dace/transformation/estimator/soap/deinsum.py) constructs Cartesian grids, subcommunicators, reductions and redistribution. | Record ownership, local domains and transfers as data before generating code. Check small virtual ranks against sequential outputs. |

The [original test loader](https://github.com/spcl/dace/blob/7688e07e522aaeeae91d216bd856d3fcfa2b9a97/dace/transformation/estimator/soap/utils.py#L74-L134) reads configured SDFG or NPBench inputs and can skip failed loads. Assert that every requested case actually ran. The pinned DaCe source tree contains Python examples under `tests/polybench`, but no serialized `.sdfg` inputs. A fresh full comparison also needs the configured datasets and a solver or matching cache. The captures are reproducible through the [separate environment](../../repro/upstream-soap/README.md).

## Proposed work and acceptance checks

Use the [engine plan](../../.scratch/plans/soap-engine.md) for milestone names. The following order puts a checkable symbolic statement before the chain implementation. A completed row should have a source, a proof and an explicit account of what remains to attain the bound.

### 1. Finish the declaration checks (A3)

The 3MM and ledger fixes below have landed in the follow-up; full source coverage is deferred in favor of representative proof cases.

- Track one row per source kernel with the original loop nest, names and dimensions, transformed statements, omitted work, initial values and required outputs. Record the paper expression, any corrected target and each DaCe variant separately.
- Keep the left-associated chain as a control. Add the independent-products 3MM and its own loop reference. Assert both the non-square update counts and which two intermediates the final statement reads. Check numerical outputs and the version graph independently.
- Add a negative check that distinguishes a free zero from an in-place input. Reconcile the Cholesky producers and the SYMM and TRMM transformations. A row with a substituted kernel needs either a proof of transfer or its own label.

### 2. Derive and check one symbolic statement (A4, with A1)

The [symbolic statement certificate](symbolic-a4.md) implements the rectangular cover path and exact ordered-domain volume. The [extent envelope](extent-envelope.md) implements active extent caps; richer version and projection proofs remain open.

- Keep a symbolic dimension map alongside the integer declaration. Preserve equalities and positivity, the exact domain volume $V$, access images, the objective $H$, the budget inequality and the execution rule. A caller must be able to specialize the result back to the finite declaration.
- For GEMM, report the cover, $\chi(X)$, $X_0$, $\rho$, leading term, continuous tile and validity conditions. Check the formula for independent $I,J,K$ before taking the square case. Verify the budget and the cap using exact arithmetic. Distinguish a feasible candidate from an upper bound on the maximum work.
- Test the $K=1$ boundary, dimensions smaller than the continuous tile and data fitting in memory. Re-solve with active extent caps or return an explicit limitation. For $\alpha=1$ use the limiting intensity when justified. Never substitute a finite minimizer into a branch with no finite minimum.
- Keep finite phase counts, rounding, initial charges and the compulsory floor separate from the asymptotic result. Compare formulas algebraically, including constants and exponents, under the declared growth regime. Use tiny enumeration and replay to catch contradictions. A few numerical substitutions alone cannot validate a formula.

### 3. Add access projections and a real stencil (A4–A5)

Use [the single-statement analysis](soap-restatement.md) to test clipped translated sets, boundaries and overlap before assuming a rectangular optimum. Both source sweeps of Jacobi-1D and their fixed boundaries are now declared. The [space-time entry proof](jacobi-space-time.md) derives the bulk intensity from arbitrary phase sets and recovers $2NT/S$ with finite boundary corrections. Example 1 by itself does not supply that result. Jacobi-2D and Heat-3D are later controls for the change of memory exponent.

For the reduced factorizations, first derive the exact update counts $N(N-1)(2N-1)/6$ for LU and $N(N-1)(N-2)/6$ for Cholesky. The desired coefficients would follow from an applicable $\sqrt S/2$ intensity bound. Prove the access split and version arguments of SOAP §5 before applying that bound. For non-injective indices such as a convolution's $i+a$, retain the overlap assumptions and mark conditional results.

### 4. Establish joint accounting (A6–A9)

SOAP §6, Theorem 1, equation (10) uses the largest applicable intensity over subgraphs containing each array. Record which computation vertices each numerator counts, which intermediate versions are incoming or produced locally, and which accumulator faces remain charged. Check the partition-budget argument and every exclusion. Track the [open questions on fused work](soap-restatement-s6.md) explicitly.

For equal-size 2MM, the two products each have $N^3$ updates. To recover $4N^3/\sqrt S$ via (10), show that the two single-statement intensities and **every relevant joint intensity** are bounded above by $\sqrt S/2$ under the same assumptions, with consistent work attribution. Summing two isolated GEMM bounds can double-count transfers. Giving each member the full phase budget can lose the coefficient. Test the joint argument against stored, streamed and recomputed intermediates. Then repeat on the actual 3MM graph for $6N^3/\sqrt S$.

Exercise shared input reads with ATAX and BiCG. Test shared storage with triangular SYRK. Restore scaling, multiple writers and interleaved factorization steps where needed. Retain the census of all 30 PolyBench rows and the eight other applications; expand coverage only where a new mathematical case or a downstream benchmark requires it. Report each outcome as **derived**, **conditional**, **different model** or **unsupported**, with evidence. Keep a separate column for whether a schedule attains the term.

### 5. Verify Deinsum schedules and communication (B1–B3)

1. Use Ziogas et al., *Deinsum: Practically I/O Optimal Multilinear Algebra* (2022), §§II and IV-E. For fused MTTKRP, check $X_0=5S/2$, $\rho=S^{2/3}/3$ and $3IJKL/S^{2/3}$ against the [capture](../../repro/upstream-soap/observed/mttkrp-open/summary.md). Convert continuous sizes into integer blocks and account for live operands. Replay the reduction order or state the extra arithmetic permission a different order needs.
2. Use the [§II chain](../../repro/upstream-soap/observed/chain-open/summary.md) to exercise a fused Khatri–Rao product and tensor contraction followed by GEMM. Following §V, record the grid per group, owner sets, replicated inputs, local domains, partial sums, collective groups, redistribution and final owners. Check virtual runs at $P=1,2,4,8$, then a non-divisible shape. Every output must agree with an independent sequential reference.
3. Define the parallel machine before pricing it. [Kwasniewski et al. (2020), §5, Lemma 9](https://arxiv.org/abs/2010.05975v1) uses private capacity $M$ per processor and a processor doing at least $\lvert V\rvert/P$ work. Its $\lvert V\rvert/(P\rho)$ comparison concerns a processor under that model. Track local slow-memory traffic, total sends, maximum sends and receives per rank, and measured time separately. Price initial replication and redistribution explicitly.
4. Compare independent and joint grid choices before MPI experiments. The [RI-TK capture](../../repro/upstream-soap/observed/ritk-open/summary.md) uses six of eight requested ranks in both groups. Report active ranks, load imbalance and storage. RI-TK also tests the repeated use of one intermediate in two operand positions. Derive its bound under each rule once the controls pass.

### Reproduce the checks

From the repository root after installation, the native suite runs the worked examples. SymPy is optional for the package and needed for the worksheet. The last command exercises the open solver and the stored upstream results in the [reproduction environment](../../repro/upstream-soap/README.md). Two checks require the pinned DaCe checkout.

```sh
python papers/notes/table2_rows.py
python papers/notes/table2_symbolic.py
python -m unittest discover -s tests -v
(cd repro/upstream-soap && python -m unittest test_open_solver test_reference test_records)
```

These commands do not invoke the original MATLAB server or execute generated MPI programs.

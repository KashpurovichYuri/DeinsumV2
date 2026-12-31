# Exact symbolic statement analysis (A4)

[Specification](../../.scratch/specs/13a-symbolic-terms.md) ·
[Engine](../../src/deinsum/symbolic.py) ·
[Comparison](table2_symbolic.py) · [Tests](../../tests/test_symbolic.py)

## Contract

The input is the same `Program` that the finite analyzer and replay use,
plus optional symbolic axis aliases. Shapes are positive integer parameters,
with equalities inferred only from shared unshifted storage dimensions or
stated explicitly by `Program.dimension_aliases` or the caller. Caller
aliases preserve the declaration's equality groups. The symmetric and
triangular builders state these relationships, so their dimension family
is recovered without extra analysis arguments. Specialization presumes the resulting declaration
is legal: changing an extent must not create out-of-bounds or unwritten
fresh destinations. Equal sample extents do not by themselves entail
symbolic equality. No kernel name or expected paper formula enters the
engine. The single-statement certificate supports two operands, an unshifted
coordinate projection for each access, a fresh final output and no
same-statement read other than the normal accumulation. Its projection cap
applies to arbitrary subsets of a supported ruled domain; the finite bound
applies to a legal trace of the full declaration.

The native phase model charges the creation of a fresh final output to its
mandatory store. In particular it charges reduction-free output projections
too; it is not SOAP's input-only continuous problem for reduction-free
statements (see [restatement, §7](soap-restatement.md)).

## Symbolic domain volume

A rectangular statement's work is the product of its axis extents. Each
unshifted rectangular access image is the product of its selected axis
extents. Identified dimension symbols combine powers, not axes: e.g.
`i,j -> N` yields two factors of N if both axes vary independently.

For an equal-extent ordered domain, translate accepted lower/upper bounds
into relations of the form $a<b$ or $a\le b$. Bounds are half-open and
clipped in the native model. For the accepted relations and equal extents,
the clipping is redundant. Partition each connected component of axes into
ordered nonempty levels of tied coordinates. With $r$ levels, its possible
values are all increasing choices of $r$ elements from $\{0,\dots,N-1\}$;
there are $\binom{N}{r}$. Each tuple of coordinates determines exactly
one such ordered partition and one increasing choice. Consequently,

$$
 V(N)=\sum_{r=1}^{d} c_r \binom{N}{r},
$$

where $c_r$ counts the ordered partitions respecting every strict or weak
relation. Expand the binomial coefficients by falling factorials in exact
rational arithmetic and multiply independent components. This proves the
polynomial for every positive integer extent, including empty small
domains. No interpolation. General affine clipping, relationships between
unequal extents and ordered components larger than six axes are explicitly
unsupported. The current image-polynomial path covers unshifted rectangles
only; general ordered projections may be piecewise.

Examples (computed, not selected by name):

| Source/control | Exact update volume |
|---|---|
| fresh TRMM | $NM(M+1)/2$ |
| triangular SYRK | $MN(N+1)/2$ |
| LU trailing update | $N(N-1)(2N-1)/6$ |
| Cholesky off-diagonal dot-product | $N(N-1)(N-2)/6$ |
| right-looking Cholesky control | $(N^3-N)/6$ |

The last four have version accounting outside the current certificate.

## Phase cap and its exact coefficient

For a set $H$ of update tuples, let $P_m(H)$ be the coordinate
projection of access $m$ and $E$ its zero-one incidence matrix. A
fractional cover $w\ge0$ satisfies $E^Tw\ge\mathbf1$.
The fractional-cover inequality for arbitrary finite sets (the entropy
form of the projection inequality, [SOAP restatement §5 and §7](soap-restatement.md))
gives

$$|H|\le\prod_m |P_m(H)|^{w_m}.$$

The solver also produces $e\ge0$, $Ee\le\mathbf1$,
$\mathbf1^Te=\mathbf1^Tw$. By LP weak duality this certifies the
minimum cover exponent, not a minimum constant among all covers.
Recheck the pair in rational arithmetic through `Cover.certify` even
when the proposer is external.

For each tensor $t$, the union of distinct addresses charged in a counting
phase has size $y_t$. Each projection onto that tensor has size at most
$y_t$; sum weights as $u_t=\sum_{m\to t}w_m$. In a fresh
single-statement computation each update is executed once. A distinct
address touched in a phase is resident at entry, is loaded in the phase,
or is first created as the result of a final output update. Cut a trace
after every $X-S$ marks (loads and first output creations, each creation
paid by the eventual mandatory store). Thus $\sum_t y_t\le X$;
all but the final phase have exactly $X-S$ marks; no intermediate
creation needs artificial charging. The argument depends neither on a
rectangular iteration domain nor on a rectangular phase.

Set $\alpha=\sum_t u_t$. Weighted AM–GM with shares $u_t/\alpha$
yields the global inequality

$$
 |H|\le\prod_t y_t^{u_t}
 \le\prod_{t:u_t>0}(u_tX/\alpha)^{u_t}
 = C X^\alpha,\qquad C=\prod_{t:u_t>0}(u_t/\alpha)^{u_t}.
$$

For integer $q=\operatorname{lcm}$ of the weight denominators, the
coefficient is represented by the positive root of an exact rational:
$C^q=\prod_{t:u_t>0}(u_t/\alpha)^{q u_t}$.
This is an upper cap on the work of any phase, even if the image sizes
required for equality cannot all be attained. A positive equality box is
reported only for distinct projections of a rectangular domain when the
exact solved side powers reproduce every AM–GM share and the product
equals the cap.

## Continuous minimum and finite bound

Adopt the stationary/limit step in DaCe's pinned
[`MaxRho.m`](https://github.com/spcl/dace/blob/7688e07e522aaeeae91d216bd856d3fcfa2b9a97/dace/transformation/estimator/soap/matlab/MaxRho.m),
but no fixed sample sizes. For $S>0, X>S$,

$$
 f(X)=\frac{CX^\alpha}{X-S},\qquad
 f'(X)=\frac{CX^{\alpha-1}((\alpha-1)X-\alpha S)}{(X-S)^2}.
$$

For $\alpha>1$ the derivative changes from negative to positive only once.
The function diverges at both ends, so the minimum of **this envelope** is
global:

$$ X_0=\frac\alpha{\alpha-1}S,\qquad
 \rho=C\left(\frac\alpha{\alpha-1}\right)^\alpha(\alpha-1)S^{\alpha-1}. $$

For $\alpha=1$, $f(X)=CX/(X-S)$ decreases to $C$, with no finite
minimizer. The reference term is $V/\rho$. The report keeps the exact
volume polynomial and can select its highest total degree under common
scaling of problem dimensions. In the superlinear branch the asymptotic
interpretation of the term as a lower bound up to relative $o(1)$ error
uses $S\to\infty$ and $V/S^\alpha\to\infty$; choosing integer
$X$ near $X_0$ has vanishing relative rounding error and the last-phase
loss is $O(S)$. In the linear branch choose budgets with
$S\ll X\ll V$ when $V/S\to\infty$. Without a growth regime,
the term is a continuous comparison expression.

For finite integer $S,X$, retain the actual counting argument:

$$
 Q\ge\max\left(Q_{\rm compulsory},
 (X-S)\max\left(0,\left\lceil\frac{V}{\lfloor CX^\alpha\rfloor}\right\rceil-1\right)
 \right).
$$

It is evaluated by the existing `phase_bound` implementation for positive
work and a nonzero cap. For zero work use the compulsory floor. The finite
method rechecks the cover against the actual declaration.
For GEMM $N=8,S=4$, $V/\rho=512$ while the strongest integer count is
511. The continuous comparison must not replace the finite proof.

Extent constraints are presently not reoptimized. `extent_violations(S)`
checks an equality box against $1\le v_a\le N_a$ by exact rational
powers; `None` means there is no certified equality box (shared storage,
ruled domain or limiting branch). Even when a proposed box exceeds some
extent, the upper cap and finite lower bound still apply. No attaining
tile or asymptotic optimality claim follows. In particular a depth-one
GEMM cannot use its unrestricted $\sqrt S$ reduction side.

## Compare with Table 2

| Declaration | Derived continuous expression | Status |
|---|---|---|
| fresh rectangular GEMM | $2IJK/\sqrt S$ | corrected cubic target; printed exponent discrepancy |
| square SYRK | $MN^2/\sqrt S$ | coefficient agrees for a different domain |
| dense SYMM | $2M^2N/\sqrt S$ | coefficient agrees for a dense control |
| fresh TRMM | $M(M+1)N/\sqrt S$ | highest degree matches; source in-place version proof open |
| triangular SYRK, LU, Cholesky | exact work only | A5 version and access proof |
| 2MM, actual 3MM | exact per-statement work | A6–A9 joint accounting |

The matched coefficients can be checked algebraically. For GEMM the three
half weights give $C^2=1/27$, $X_0=3S$, $\rho^2=S/4$.
For square SYRK the grouped weights $(1,1/2)$ yield $C^2=4/27$,
$X_0=3S$, $\rho^2=S$. The dense SYMM and fresh TRMM controls have
the same cover as GEMM and different symbolic volumes. No schedule
attainment for these terms is inferred from coefficient agreement alone.
The [complete census](soap-table2.md#table-2-targets) still records all
38 paper rows. Most lack a native declaration or proof.

## Reproduce

```sh
PYTHONPATH=src python papers/notes/table2_rows.py
PYTHONPATH=src python papers/notes/table2_symbolic.py
PYTHONPATH=src python -m unittest tests.test_symbolic tests.test_table2_rows tests.test_controls.Table2RowTests -v
```

The symbolic implementation has no new dependency and does not run
MATLAB or a numerical fit. The older finite `analyze_io` report remains
unchanged; the new API supplies a narrower, explicit certificate and can
count fresh ruled statements for which that older report states only a floor.

## Next acceptance step

[Extent-aware envelope](../../.scratch/tickets/13a-symbolic-terms/03-extent-aware-envelope.md)
is the next bounded task. Add singleton extent caps to the cover family,
derive the active regimes, and compare against actual finite traces.
Keep the mathematical validity of each cap independent of the solver
that proposes it. Then derive the shifted images and both sweeps of
Jacobi-1D, followed by A5's access/version rules for triangular SYRK,
LU and Cholesky. The next whole-program control is the true 2MM/3MM
dependence graph, not a sum of isolated GEMM bounds.

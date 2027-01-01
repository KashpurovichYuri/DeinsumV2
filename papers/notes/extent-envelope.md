# Extent-aware phase caps (A4)

## What is being limited?

An unrestricted continuous equality box for GEMM has three sides
sqrt(S), with X=3S. If the reduction extent K is smaller than sqrt(S),
no such box exists inside the domain. Still, the unrestricted inequality
on arbitrary phase subsets remains valid. A clipped schedule is a separate
object. A bound derived without extents cannot be wrong merely because
the equality box is infeasible; it can be loose or uninformative.

## Augment the cover

For a set H of updates in a supported fresh statement, let E be its
access/coordinate incidence matrix. Let w be access weights, and p be
weights of virtual singleton-coordinate projections. The sufficient
condition is E^T w + p >= 1, with nonnegative rational weights. By the
fractional-cover inequality, and because each singleton has at most N_a
distinct values,

$$
|H| \le \prod_a N_a^{p_a}\prod_m |\pi_m H|^{w_m}.
$$

When several access components read the same physical tensor, replace
their image sizes by the cardinality of their union and combine their
weights. Write the resulting weights as g_j, and alpha = sum(g_j).
Only these physical tensors consume the phase budget X. Weighted AM–GM
now gives the individual cap

$$
\chi_i(X)=C_i(N)X^{\alpha_i},\qquad
C_i(N)=\prod_a N_a^{p_a}\prod_{j:g_j>0}(g_j/\alpha_i)^{g_j}.
$$

A zero access exponent yields a constant cap; the exact domain volume V
is at most the all-singleton cap and is retained separately.

## Exact active sets and regime selection

For any fixed access weights use the least singleton weights
p_a=max(0,1-(E^Tw)_a). Every vertex of the augmented cover polyhedron has
these singleton weights (otherwise perturb a redundant singleton). For
each region of w-space the residual map is affine; its boundaries are
w_m=0 and (E^Tw)_a=1. Conversely a vertex must have enough independent
such equalities to determine w, since an undetermined w can be varied in
both directions inside the active affine face. Enumerate all independent
intersections, keep nonnegative w, compute p, and certify every augmented
cover. Include the native cover's centroid too. This enumeration scales
combinatorially with the number of access rows; it does not enumerate
problem-size values or update subsets.

This is a family of valid upper caps. It need not find the nonlinear
AM–GM coefficient optimum over all continuous cover weights. Nor is
min_i chi_i guaranteed to be attainable by a clipped rectangular box.

The cap regime for member i is given by all inequalities

$$ C_i(N)X^{\alpha_i}\le C_j(N)X^{\alpha_j}. $$

For unequal exponents the crossover is
X=(C_j/C_i)^(1/(alpha_i-alpha_j)); equal exponents need a comparison of
coefficients. The monomials and all these conditions remain symbolic.
At a specified shape compare positive rational powers by raising both
sides to a common integer power. No sample size or floating-point
threshold decides the regime, and equalities retain both branches.

For alpha>1 differentiate chi_i/(X-S). Its derivative has the sign of
(alpha-1)X-alpha*S, yielding X_i=alpha*S/(alpha-1). Substitution gives

$$
\rho_i=C_i(N)\frac{\alpha_i^{\alpha_i}}{(\alpha_i-1)^{\alpha_i-1}}
 S^{\alpha_i-1}.
$$

For alpha=1 the infimum is C_i(N) as X tends to infinity. Compare these
unsaturated intensity branches symbolically too. Infimum of the minimum
over the finite family equals the minimum of the individual infima.
The exact finite work cap V, however, would make the unrestricted
continuous infimum zero. Do not insert V into that continuous
minimization; the work/rho terms only have asymptotic meaning when
saturation and the last incomplete phase are negligible. For a linear
branch this requires S much smaller than X, which in turn must be much
smaller than V/C_i.

## GEMM example

The ordinary half-weight cap is (X/3)^(3/2); the interior intensity is
sqrt(S)/2. The cover choosing only the output projection ij and the
singleton k gives K X, with intensity K. Their cap crossover is
X=27K^2; their intensity tie is S=4K^2. These two thresholds are
different from the box infeasibility threshold S=K^2: the certificate
family is not the exact clipped-box optimization.

At I=J=100, K=4, S=324, the unrestricted box side is 18, its intensity
is 9, and the extent branch has intensity 4. The unsaturated work/rho
expression from that branch is IJ; the compulsory floor is 10,800 words.
The finite strongest lower bound still equals the floor. The branch
selects a stronger phase cap, not necessarily a stronger final bound.

## Finite count

For integer budgets use exact floors, with full-domain cap:

$$
c(X)=\min(V,\min_i\lfloor \chi_i(X)\rfloor),\qquad
Q\ge\max(Q_{comp},(X-S)\max(0,\lceil V/c(X)\rceil-1)).
$$

For positive work and a usable budget, the phase term decreases with the
cap. Therefore maximizing it over budgets for the pointwise minimum
equals maximizing each independent phase term over budgets and choosing
the strongest. The constant full-volume cap contributes zero full
phases, so the ordinary finite optimizer can operate on the nonconstant
branches. Its exact integer stopping proof is preserved; the report also
retains the augmented cover witness. A claimed finite bound does not
use an asymptotic expression in place of counting.

## MATLAB correspondence and limits

At the DaCe pin, soap/matlab/MaxRho.m forms a Lagrangian and KKT equations
using gradient and solve, then differentiates the resulting intensity in
X and takes stationary roots or a limit. Its constraints assume S>=1000,
X>=1001 and tile variables >=1; its ordering evaluates the competing
expressions at S=1000. Our restricted monomial problem replaces these
steps with exact rational active-set solving, analytic derivatives,
symbolic inequalities and finite specialization, without assuming those
sample thresholds. A future exact or certified interval KKT adapter for
non-monomial objectives and actual clipped tile lengths is still needed
at A4/B1. Its outputs must be checked against the declared extents and
physical budget before schedule replay.

## Verification

Run:

    PYTHONPATH=src python -m unittest tests.test_extents -v

The tests enumerate every nonempty subset of small GEMM, shared-storage
SYRK, ruled TRMM and an uneven four-axis contraction, count actual
distinct words, check each cap, and compare the optimizer with exhaustive
integer budgets. Tests include depth one, regime ties, a fully fitting
problem and independent replay. The full native suite after the extent
commit ran 606 tests, all passing. The four algebraic Table 2 comparisons
are unchanged; the additional branches are derived from declarations and
not from expected table terms.

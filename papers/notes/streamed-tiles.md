# B1: physical streamed output tiles

**Status:** implemented for fresh rectangular coordinate Programs under
the native declared ordered-reduction contract. No point enumeration in
the planner; replay is finite and enumerates the actual trace. Rank,
number of input factors and number of reduction axes are unrestricted
within this domain class. In-place/multiwriter, offsets, ruled domains,
source stencils, and fusion require different lowering policies.

## Exact sufficient peak and traffic

Let F be the free axes, n_a their extents, b_a an integer tile side
(1 <= b_a <= n_a), R the reduction axes, D the product of their
extents, and f a factor projection. Keep the output tile resident,
load the union of factor strips for one ordered reduction tuple,
execute the updates, drop the factor words and repeat. Store completed
outputs once. Materialize stages between statements. Sufficient peak,
upper bound on reads, and exact writes are respectively

    P = prod_F b_a + sum_f prod_(F intersect f) b_a
    L = D * sum_f [prod_(F intersect f) n_a *
                    prod_(F minus f) ceil(n_a/b_a)]
    W = prod_F n_a.

Summing individual operand projections is conservative if they alias.
Both formulas include partial boundary tiles; the read formula follows
by summing all clipped strip cardinalities. NoFit for this policy is
not an infeasibility proof about all policies.

The planner tries scaled analytical seeds plus axis/role-bundle
balanced candidates, shrinks by integer bisection, and grows axes in
two orders within the sufficient peak. It ranks by the proved upper
bound. The lower-bound certificate is unchanged. This is a proposal
search, not a global nonlinear optimization or a claim to find the
best tile even in this family. The lowering independently validates
the complete manifest, emits loads/drops and ordered updates, and
strict replay checks completeness, peak and traffic.

## Leading-term check (not just a fitted slope)

For square GEMM with N=q² and S=q²+2q, choose free sides q,q;
the footprint is exactly S and q divides N. The formula gives

    Q = 2*N³/q + N².

The lower leading term is 2*N³/sqrt(S). Their ratio tends to 1 as
q grows, S/N² tends to zero, and the finite certificate corrections
are lower order. The candidate planner includes this balanced
shape and chooses a no-worse upper bound. This establishes leading
asymptotic attainment in that regime, not exact finite optimality.

The same construction applies to the bundled example
abuv,uvcd->abcd with a=c=u=N=q² and b=d=v=2:
I=a*b, J=c*d, K=u*v, free sides q on a,c and 1 on b,d.
The peak is q²+2q, Q=2*I*J*K/q+I*J, and the leading lower term
is 2*I*J*K/sqrt(S). Equal-size chains of matrix products in the
long-depth regime similarly sum the stage upper bounds and have
lower-order intermediate stores. General shapes, batches and direct
n-ary expressions are not automatically tight: for the direct
ij,jk,kl->il statement the cover derives a term 4*I*J*K*L/S.
Output-stationary single-reduction-tuple streaming has not been
shown to attain that exponent. Dependency-compatible reduction
blocking, partial accumulator lifetimes and fusion are next.

## Reproduce

    from deinsum import analyze_certified, gemm, plan_streamed_tiles, replay_streamed_tiles
    selection = analyze_certified(gemm(8,8,8),16)
    plan = plan_streamed_tiles(selection)
    run = replay_streamed_tiles(plan)
    assert (plan.peak_upper, run.peak, run.traffic) == (15,15,448)
    assert selection.lower_bound <= run.traffic <= plan.traffic_upper

Run `PYTHONPATH=src python -m unittest tests.test_tile_planning`.
Tests verify analytic counts against actual replay, numeric tensor
contractions, aliases, rejection of forged manifests and the exact
asymptotic formula on the indicated families. The large-shape checks
use analytic traffic counts, not an infeasible large trace replay.

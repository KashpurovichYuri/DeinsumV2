# B1: physical streamed output tiles

**Status:** implemented for fresh rectangular coordinate Programs under
the native declared ordered-reduction contract. No point enumeration in
the planner; replay is finite and enumerates the actual trace. Rank,
number of input factors and number of reduction axes are unrestricted
within this domain class. In-place/multiwriter, offsets, ruled domains,
source stencils, and fusion require different lowering policies.

## Exact sufficient peak and traffic

Let F be the free axes, R the reductions in actual declared
chain order, n_a their extents, b_a integer sides (1 <= b_a <= n_a)
and f a factor projection. Hold the output tile across all reduction
blocks. To preserve the exact chain order, all reduction axes preceding
a chosen blocked axis have side one, and its inner suffix must span
the full extents. The unit-reduction policy is also retained. A block
loads all projected factor words needed for its contiguous interval,
runs the ordered updates, and drops those inputs. Store the completed
output once; materialize stages between statements.

    P = prod_F b_a + sum_f prod_((F union R) intersect f) b_a
    L = sum_f [prod_((F union R) intersect f) n_a *
               prod_((F union R) minus f) ceil(n_a/b_a)]
    W = prod_F n_a.

For a unit reduction block these reduce to the previous formula
with D=prod_R n_a. Each `TensorBlock` records its array, role axes,
full storage shape/words, and resident shape/words. The plan's
`intermediate_blocks` lists the materialized intermediate outputs.

Summing individual operand projections is conservative if they alias.
Both formulas include partial boundary tiles; the read formula follows
by summing all clipped strip cardinalities. NoFit for this policy is
not an infeasibility proof about all policies.

The planner tries scaled analytical seeds plus axis/role-bundle
balanced candidates; where a factor omits reduction axes it also
tries each permissible full-suffix family. It shrinks by integer
bisection and grows axes in two orders within the sufficient peak. It ranks by the proved upper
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
For the direct three-factor CDAG, let I=J=L=q², K=q,
S=4q², with reduction order j,k. Choose all four sides q, so k
spans its entire extent and each j-block is contiguous. The four
resident role projections have q² words each. The exact traffic is

    Q = 3*q^5 + q^4,    Q_lower,leading = q^5.

The finite lower term approaches q^5 (exact budget X=2S, four
projection cap (X/4)^2, incomplete phase correction O(S)).
The ratio of this explicit policy to the leading lower term
tends to 3, not 1. Unit reduction streaming, by contrast, must
reload at least 2 W / sqrt(S)=q^6 across the two outer factor
roles: b_i*b_l<=S implies 1/b_i+1/b_l>=2/sqrt(S).
Thus the block policy achieves the right **order** on this family,
removing an asymptotic factor q, but not the optimal coefficient.
General noncontiguous reduction geometry, partial-accumulator
lifetimes, invariant operand retention and fusion remain open.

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

# 10 · Derive SOAP work, data and tile results natively

**Status:** superseded 2026-12-26 by the [engine plan](../plans/soap-engine.md),
which rewrites this stage after its fundamentals; none of its tickets has started. [Roadmap](../plans/09-20.md) · [09 evidence](09-analysis-and-ri.md)
· [existing certified covers](../../papers/notes/certified-covers.tex).

## Problem and solution

The package already derives continuous references and certified finite phase
counts. The [pinned MTTKRP run](../../repro/upstream-soap/observed/mttkrp-open/summary.md)
recovers the leading expression with a supplied open reply. We want to
derive the optimization problem from a declaration, solve the first useful
finite and continuous cases and reuse the mathematics for assigned rank work.
Make SOAP the principal method. Extend the existing implementation in place.

1. As a researcher I want the actual objective, projections and constraints, so a change of solver can be distinguished from a change of model.
2. As a user I want both the continuous shape and the strongest supported finite count, so I know what can safely be claimed at my extents.
3. As a planner I want the necessary projected data for a given work assignment, so the same checked cap informs rank decomposition.
4. As a reviewer I want a certificate I can check without installing the proposing solver, so a floating-point solution cannot silently reverse a bound.
5. As a method author I want a proof using a different inequality to coexist with SOAP without implementing a cover solver.

## Decisions

Follow [SOAP §§2, 4 and 6](https://doi.org/10.1145/3409964.3461796),
Deinsum §§IV–V and the [pinned decision record](../tickets/09-analysis-and-ri/09-dace-decisions.md).
Begin with dense coordinate projections and a declared statement or legal
group, not a path optimizer. Reuse semantic accesses, work powers, internal
value correspondences, charged classes and union-address accounting. Distinguish
the upstream simplification from the mathematical problem used for proof.

### Three questions about the same data

* **Work.** At budget `X`, bound prescribed updates on the specified point
  sets with the specified projected footprint. For a rectangle with real
  lengths `1 ≤ dᵢ ≤ Nᵢ`, maximize the declared work monomial subject to the
  sum of projected sizes being at most `X`. Record the feasible domain and
  whether integrality or extent constraints were relaxed. Counting separate
  projections of aliased storage needs a union argument. Reject unhandled
  overlap. A feasible shape gives a construction in that problem, not an
  upper bound on the optimum. A rectangle optimum alone says nothing about
  a nonrectangular set unless a theorem relates them.
* **Data.** Given a certified nondecreasing upper cap `c(X)` on the relevant
  class, work `W>0` needs at least the first integer `X` with
  `floor(c(X)) ≥ W`. Certify the bracketing inequalities and monotonicity.
  Treat zero work, unattainable work, zero caps and unsupported inversions
  explicitly. A lower bound on data need not be sufficient for a real set.
* **Shape.** Solve equality conditions separately, with positive shares,
  active constraints, extents and feasibility checked. A continuous or
  rounded shape is a proposal until replayed. Failure to obtain a shape
  does not erase the certified cap. No public method registry is required.

### Controls for Deinsum §IV-E

On `x[j,k,l]=v[j,l]w[k,l]`, `u[i,l]+=t[i,j,k]x[j,k,l]`, count **consumer**
updates `W=N_i N_j N_k N_l`. Charge the projections `ijk,jl,kl,il` for
consumers making their products locally in the relevant set. The pinned
request includes `IL`. The displayed constraint in Fig. 4/§IV-E omits it:
at `X=20`, `(2,2,2,3)` fits the printed input-only budget and does 24
updates versus 16 at `(2,2,2,2)`. Preserve this difference; see the
[derivation and countercheck](../../papers/notes/mttkrp.tex).

For four **distinct** tensor identities the certified cover
`(2/3,1/3,1/3,1/3)` and weighted AM–GM give

```text
χ(X) = (2X/5)^(2/3) (X/5)
IJK = 2X/5,  JL = KL = IL = X/5                 (rectangle equality)
I = J = K = (2X/5)^(1/3),  L = I²/2
X* = 5S/2,  ρ = χ(X*)/(X*−S) = S^(2/3)/3
Q_ref = W/ρ = 3W/S^(2/3)
```

The last two lines minimize continuous intensity for this **uncapped
homogeneous** expression at `X>S`. The equality shape is
`(S^(1/3),S^(1/3),S^(1/3),S^(2/3)/2)` where all sides are admissible.
At `S=8`, `8⁴` gives 3,072; at `S=64` the sides are `(4,4,4,8)`.
The pinned schedule marks `j` as streaming. Neither footprint nor leading
term gives a finite peak, a per-rank send count or an all-traces certificate.
In particular, making `x` on the same rank need not make it in the same
sequential counting phase.

### Finite accounting and solvers

For a finite rectangle optimum, work saturates at total work. Minimizing
that saturated function divided by `X−S` over unbounded `X` tends to zero
and is invalid as a phase argument. For arbitrary traces keep [08's
integer accounting](08-analyze-io.md) when certified:
`(X−S)(ceil(W/c)−1)−A` with positive integer cap `c`, `X>S`, artificial
charges `A` and no full-phase charge for the last partial phase. Keep
local/incoming supply, compute-once and conditional locality distinct.
Document any new stopping proof, including where all work fits.

Select the mathematical method independently of its numerical solver.
Start with exact enumeration, rational checks and closed forms. Preserve
`CoverProposer` for incidence problems. Permit optional HiGHS, symbolic
or geometric optimization adapters only for a demonstrated problem.
An LP dual certificate, exact inequalities or justified outward enclosures
can establish an upper cap; a primal maximizer candidate or tolerance alone
cannot. Leave unverified optima heuristic and unsupported problems explicit.
No mandatory DaCe, MATLAB, SymPy, SciPy or conic solver.

## Tests and work order

Use the public analysis and replay interactions, tiny independently enumerated
rectangles and arbitrary subsets, brute-force budget scans and matched U0–U2
requests. Include GEMM, batched GEMM, MTTKRP, a chain, repeated storage,
unit and unequal extents. Keep symbolic sizes non-enumerating in the report.

1. [10/01 · Derive the SOAP problem](../tickets/10-native-soap/01-problem.md)
2. [10/02 · Certify continuous and constrained cases](../tickets/10-native-soap/02-rectangles.md)
3. [10/03 · Invert an applicable work cap](../tickets/10-native-soap/03-inverse.md)
4. [10/04 · Check integer phase selection](../tickets/10-native-soap/04-finite.md)
5. [10/05 · Compare method and solver choices](../tickets/10-native-soap/05-comparison.md)

General affine domains, automatic factorization selection and network
claims are out of scope. A tighter joint local/incoming cap is independent
research; it must cover every budget split and shared address.

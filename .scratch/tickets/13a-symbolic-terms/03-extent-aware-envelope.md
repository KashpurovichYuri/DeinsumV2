# A4 next: certify extent-aware work caps

Status: implemented, 2027-01-01. See the [derivation and verification](../../../papers/notes/extent-envelope.md). Exact optimization over the enumerated cap family is complete; nonlinear clipped-box tile optimization remains A4/B1.

Extend the fractional-cover certificate to include singleton coordinate
projections with cardinality at most their declared extent. For a feasible
cover with access weights w and extent weights p, every phase satisfies

`|H| <= product(N[a]**p[a]) * C(w) * X**sum(w)`.

Group access weights by storage tensor before weighted AM–GM. Work with
a family of independently certified caps and their pointwise minimum;
a sample-based ordering cannot decide symbolic dominance. Keep the full
domain volume as an additional trivial cap. Do not promise an attaining
box for every envelope. Handle constant caps and unit exponents separately.

Acceptance:

- Independent rectangular GEMM with K=1, K below the unrestricted square
  side, and all data fitting in S; compare exact finite bounds and replay.
- Enumerate the relevant symbolic regimes of the cap family and retain
  inequalities for switches, stationary minima and limits, including ties.
- Generalize to an uneven tensor contraction without naming a kernel;
  use exact rational-power comparisons or certified intervals at boundaries.
- A finite cap must never shrink below the count of any enumerated legal
  update subset with that budget. An infeasible or unknown equality box
  is not a failed cap.

Next: [Jacobi-1D space-time accounting](05-jacobi-space-time.md), then the A5 access/version cases. Leave joint 2MM/3MM
accounting to A6–A9.

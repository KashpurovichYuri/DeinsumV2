# Terminal roles and ordered reduction blocks

## 1. Terminal roles under fixed-CDAG repeats

Reuse the symbolic whole-writer finality and role-disjointness
certificate of ordered_projections, but not its compute-once
contract. Count the first execution of each mandatory logical
update; mark the first execution of each terminal logical writer
of the destination storage. Every touched address is charged by
entry/load along its actual prior-version chain. If an address is
both counted destination and terminal factor in a phase, the first
terminal execution lies between the first counted update and the
actual factor read since every writer consumes its prior version.
That phase has the additional mark for that address. At most one
such mark per address over the complete trace. This establishes the
same role cap, not the same optimal schedule or fixed-capacity
equivalence of physical and vertex models.

Acceptance: symbolic no-enumeration checks for LU/Cholesky,
independent phase role-image and mark audit, replay traces with
recomputed predecessors (including older saved versions), finite
bound at the trace capacity under arbitrary vertex permissions.
Refuse nonterminal factors and writers without previous-value
dependencies. Keep address-union fallback as a separate proof.

## 2. Ordered reduction-block streaming

Extend materialized fresh-coordinate tiles with full-size tensor and
factor-block manifests. Hold the free output tile over its complete
chain. Use contiguous rectangular subchains: all outer reduction
axes singleton, one chosen blocked axis, all inner axes full.
This preserves the declared chain (not necessarily the spelling of
the reduction attribute). Project each full block onto input roles,
derive a sufficient simultaneous footprint and exact separated-role
read count including clipped tails; aliased input role sum remains
an upper bound. Lower and replay the explicit trace. Keep unit
reduction blocks as fallback; choose among monotone candidate
shapes, no claim of global nonlinear optimality.

Acceptance: independent reference with ordered nonassociative
version updates, different reduction order, partial tails, arbitrary
rank and n-ary projections, large symbolic/count-only test;
compare with prior single-step policy and same-contract lower bound.
Show an asymptotic family with an improved exponent or coefficient
where reduction reuse is certified. General noncontiguous blocks,
partial accumulators crossing tiles, fusion and distributions remain
separate.

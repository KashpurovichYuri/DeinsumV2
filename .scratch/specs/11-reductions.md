# 11 · Verify reduction arithmetic and signed results

**Status:** planned; re-pointed 2026-12-26. [01](../tickets/11-reductions/01-partials.md) and
[02](../tickets/11-reductions/02-repeat-work.md) move forward as the least permission [SOAP's class](../plans/soap-engine.md)
needs, and [03](../tickets/11-reductions/03-signed-output.md) and [04](../tickets/11-reductions/04-connected-graph.md) are
parked with RI. [Roadmap](../plans/09-20.md) · [ordered model](03-ordered-contractions.md)
· [recomputation](07-recomputation.md) · [benchmark](09-analysis-and-ri.md#benchmark-contract).

## Problem and solution

The current accumulator has one writer and an ordered chain. A split
reduction may regroup terms, and a one-output RI iteration has coefficients
and subtraction. Give the verifier enough information to check each change
independently. Start with one split sum and one signed combination; keep
the current ordered call working without new arguments.

1. As a numerical user I want the original scalar order by default, so results do not silently change when a tile or a grid changes.
2. As a schedule author I want to declare precisely which partial sums are legal, so a valid blocked reduction can be checked.
3. As a reviewer I want missing, repeated and illegal terms rejected even on all-zero data.
4. As a chemist I want one `J − K` with exactly one factor of one half, so mandatory stores follow actual observability.
5. As an analyst I want to permit redoing a product independently of regrouping a sum, so each proof carries only the assumptions it needs.

## Decisions

* **Ordered** keeps the prescribed left fold, identity, operand order and
  accumulator semantics. **Associative** permits parenthesization preserving
  the ordered leaf sequence. **Associative-commutative** also permits leaf
  permutations. State identity, leaf operation and precision. A proof of
  exact equivalence or explicit permission is required for floating-point
  changes; tolerances test results, not permission. Reassociation of `+`
  does not grant distributivity, contraction-path changes or moving a scale.
* A leaf names the original statement, output address and reduction point.
  A partial sum identifies its covered leaves, value version and destination.
  Replay checks operands, disjoint combination, complete coverage at the
  required output, order when required, memory for live partials and traffic.
  Count partial merges and extra arithmetic separately from prescribed
  updates. A virtual rank with no work may supply the identity only.
* Preserve selective recomputation and the one-final-result rule. A later
  pass of a permitted intermediate never justifies consuming a contribution
  twice. Account for prescribed and executed updates; if a finite extra-work
  allowance is requested, check it independently. Do not apply a chain proof
  to a tree without verifying its premises again.
* Represent a signed or scaled observable explicitly, initially with a
  single producer per value. For the dense path compute unscaled exchange
  `Z`, then `Y=J−(1/2)Z`. Allow separate `K=(1/2)Z` and optional `h+Y`
  as different output contracts. State the costs of ephemeral values,
  constants, temporaries, stores and any in-place reuse. A diagnostic
  control needing `J,K` cannot be replaced with just `Y`.
* Keep arithmetic permissions, placement and method selection independent.
  A report must decline any unsupported proof for the new semantics while
  retaining sound floors and replay evidence. U3 supplies its graph to
  DaCe and records separately what the analyzer and the adapter do.

## Tests and work order

Verify legality with explicit contribution identities as well as independent
signed numerical checks. Keep [09's reduction controls](09-analysis-and-ri.md#reduction-controls)
and a cancellation-sensitive floating case. Check unchanged ordered traces
and reject an illegally reordered trace with numerically identical results.

1. [11/01 · Ordered and partial reductions](../tickets/11-reductions/01-partials.md)
2. [11/02 · Independent work permissions](../tickets/11-reductions/02-repeat-work.md)
3. [11/03 · One scaled signed result](../tickets/11-reductions/03-signed-output.md)
4. [11/04 · U3 connected comparison](../tickets/11-reductions/04-connected-graph.md)

General graph rewrites, optimal reduction trees, collectives and placement
search are later work. The first demonstration needs only a checked
reduction tree, not a general new schedule language.

# Indexed GEMM: one statement, two graph views

**Tickets:** [Replay an indexed statement](../tickets/02-indexed-gemm/01-indexed-replay.md) ·
[Recover the exact and tiled results](../tickets/02-indexed-gemm/02-indexed-schedules.md) ·
[Generate both graph views](../tickets/02-indexed-gemm/03-graph-views.md).

## Problem statement

The baseline GEMM computes logical addresses from fixed matrix names and
row/column fields. It verifies a six-word threshold, but that does not show
that the same machinery can interpret a different access map. The cube in
the paper also invites two readings: its edges describe addresses shared by
updates, while a directed computational edge says which update consumes a
particular value. We need to recover both views from the program.

## Solution

Describe GEMM once as an indexed statement. Keep its iteration coordinates,
tensor addresses, reduction order, and memory moves distinct. Use this
description to run the existing examples, to change the representation of
one input, and to draw a selected part of the computation for a reader.

## User stories

1. As a kernel author, I can declare $A$ of shape $(m,d)$, $B$ of shape
   $(d,n)$ and $C$ of shape $(m,n)$ without allocating numerical values.
2. As a kernel author, I can instead declare a supplied $T$ of shape $(n,d)$
   with $T_{jk}=B_{kj}$ and change only the right operand's access map and data.
3. As a schedule author, I can run the same search and tiling algorithms
   for either declaration and pass their addressed traces to independent replay.
4. As an analyst, I can obtain per-tensor projections from the statement and
   use the established GEMM bound without expanding a graph for every update.
5. As a reader, I can pick out a shared input and a reduction dependency in
   the same example and trace each diagram edge back to the statement.

## Implementation decisions

- The domain is $(i,j,k)\in[m]\times[n]\times[d]$. An access identifies a
  named tensor and an ordered tuple of its coordinates; a tensor's identity
  and shape specify neither its owner nor its location in memory. For GEMM,
  independent $(i,j)$ chains may interleave; each chain advances in $k$.
- The statement specifies the maps for both inputs and the accumulator.
  The exact search, schedule generation, replay, projection checks and graph
  queries consume that description. Preserve existing standard-GEMM callers
  and witnesses. A supplied transposed input incurs no transpose operation.
- Replay checks a trace against the statement, initial inputs, and capacity.
  It checks the reduction order, operand residence, final output, and traffic
  independently of the method that generated the trace.
- Derive two views on demand. In the scalar computational DAG, an update
  consumes its inputs and the preceding accumulator version (a free zero for
  the first update). In the address-sharing view, one hyperedge groups the
  updates accessing each address. Use explicit indices and tensor identities
  in both views; do not impose ordering merely because two updates read the
  same word.
- Generate the complete tiny cube and a selected DAG excerpt from the same
  statement and show them side by side in the note. Mark omitted neighbors
  at the excerpt boundary. The symbolic analysis must remain usable without
  enumerating all updates.

## Testing decisions

| Example | Observable result |
|---|---|
| Standard GEMM | All existing checks still pass. The $2\times2$ search returns 2,520 orders, with peaks `6:400, 7:1544, 8:504, 9:72`. Independent replay verifies a six-word witness with eight reads, four writes and the direct numerical product. |
| Unequal extents $(m,n,d)=(2,3,5)$ | The address projection counts are $(10,15,6)$. At $(1,2,4)$ the right address is $B_{4,2}$ or $T_{2,4}$, respectively; equal counts alone would not detect a swapped map. |
| Supplied transposed operand | Use nonsymmetric input data and a numerical reference computed independently of the declared maps. For the same schedule policy, both declarations give the same product, reads, writes, and peak; right-operand addresses correspond by transposition. Exercise search on a tiny instance and replay a tile on the unequal extents. No separate transposed search, replayer, or graph builder. |
| Three-update excerpt | For $(0,0,0)$ and $(0,1,0)$, show fan-out from $A_{00}$ with no dependency between the consumers. Show the version of $C_{00}$ produced by $(0,0,0)$ flowing to $(0,0,1)$. Label inputs, updates, and omitted context unambiguously. |
| Whole address-sharing view | The tiny cube has eight updates and twelve labeled two-vertex hyperedges. On a longer $j$ axis, the group for $A_{ik}$ contains every corresponding $j$, not a chain of pairwise dependencies. Relabeling $B_{kj}$ as $T_{jk}$ preserves the groups of updates. |

Keep examples in module and public-interface docstrings runnable. Verify graph
relationships and outputs through the public behavior, not the diagram's
layout or a particular Python class hierarchy.

## Out of scope

Computing the exact traffic of $8\times8$ GEMM at $S=8$; changing reduction
semantics; MTTKRP, fusion or RI kernels; a general symbolic solver; process
distribution, a physical tensor layout, or a C implementation. The transposed
operand establishes invariance under a bijection of input addresses in the
scalar-word model, not equivalence of cache-line behavior.

## Further notes

Use COSMA §§5.1–5.2 for its distinction between update vertices and matrix
projections, and SOAP §§4.5 and 5.2 for the projection bound and value
versions. The [original GEMM spec](01-gemm.md) and
[worked proof](../../papers/notes/gemm.pdf) remain the comparison baseline;
the [glossary](../../GLOSSARY.md) defines the terms used in both graph views.

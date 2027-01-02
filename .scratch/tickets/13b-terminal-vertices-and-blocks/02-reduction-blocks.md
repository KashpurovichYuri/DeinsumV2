# Ordered reduction blocks

[Spec §2](../../specs/13b-terminal-vertices-and-blocks.md#2-ordered-reduction-block-streaming).
Add block footprint, intermediate tensor ledger, planner and replay
lowering. Test exact count, order, clipping and asymptotic shape under
same contract. Keep old unit policy as a candidate.

Implemented: [streamed tiles](../../../papers/notes/streamed-tiles.md);
tensor full and resident shapes, contiguous chain blocks, preserved
nonassociative update order and exact clipped counts. Direct three-factor
growth family achieves correct order with coefficient ratio 3; no claim
of a universally attaining tile. Full suite 714 tests passed before
the independent Cholesky research witness.

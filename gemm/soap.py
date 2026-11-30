"""Compare a single-statement SOAP-style bound with an output-tiled schedule.

The bound concerns every legal schedule; replaying the tile trace measures
one particular schedule. See sections 3 and 4 of ``papers/notes/gemm.pdf``
for the projection budget and the input traffic of clipped edge tiles.
"""

from collections.abc import Iterator
from math import isqrt

from .model import Gemm, Move, Update


def phase_bound(program: Gemm, capacity: int) -> int:
    """Lower-bound reads plus writes in scalar words at projection budget X=3S.

    Take the larger of compulsory traffic and the charge for full phases.
    Here S is ``capacity``; S < 3 cannot hold the two inputs and accumulator.
    This is a lower bound even when no attaining schedule is known.

    >>> phase_bound(Gemm(rows=8, cols=8, depth=8), capacity=8)
    368
    """
    if capacity < 3:
        raise ValueError("a scalar update requires at least three words")
    work = program.rows * program.cols * program.depth
    compulsory = sum(tensor.size for tensor in program.tensors)
    # floor((X/3)**(3/2)) at X=3S, rounded exactly even for large integers.
    updates_per_phase = min(work, isqrt(capacity**3))
    full_phases = (work - 1) // updates_per_phase
    return max(compulsory, 2 * capacity * full_phases)


def tiled_trace(program: Gemm, block: int) -> Iterator[Move | Update]:
    """Yield moves and updates for a C tile of up to ``block`` rows and columns.

    Each reduction step loads one A column segment and one B row segment.
    A full tile of width b needs b*b + 2*b fast words. Edge tiles are
    clipped; input segments are discarded before processing the next tile.

    >>> from gemm.replay import replay
    >>> p = Gemm(8, 8, 8)
    >>> ones = [[1] * 8 for _ in range(8)]
    >>> result = replay(p, ones, ones, capacity=8, trace=tiled_trace(p, block=2))
    >>> result.reads, result.writes, result.peak
    (512, 64, 8)
    """
    if block < 1:
        raise ValueError("block width must be positive")
    stmt = program.statement
    for i0 in range(0, program.rows, block):
        rows = range(i0, min(i0 + block, program.rows))
        for j0 in range(0, program.cols, block):
            cols = range(j0, min(j0 + block, program.cols))
            for k in range(program.depth):
                # Each input projection ignores one output axis; any coordinate
                # on that axis gives the same segment.
                panel = [stmt.left.word(Update(i, j0, k)) for i in rows]
                panel.extend(stmt.right.word(Update(i0, j, k)) for j in cols)
                for word in panel:
                    yield Move("load", word)
                for i in rows:
                    for j in cols:
                        yield Update(i, j, k)
                for word in panel:
                    yield Move("drop", word)
            for i in rows:
                for j in cols:
                    dest = stmt.output.word(Update(i, j, 0))
                    yield Move("store", dest)
                    yield Move("drop", dest)

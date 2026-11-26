"""Single-statement projection bound and an output-tiled GEMM schedule."""

from collections.abc import Iterator
from math import isqrt

from .model import Gemm, Move, Update, Word


def phase_bound(program: Gemm, capacity: int) -> int:
    """Finite lower bound in words at X=3S; see papers/notes/gemm.tex, §3."""
    if capacity < 3:
        raise ValueError("a scalar update requires at least three words")
    work = program.rows * program.cols * program.depth
    compulsory = program.rows * program.depth + program.depth * program.cols + program.rows * program.cols
    # floor((X/3)**(3/2)) at X=3S, rounded exactly even for large integers.
    updates_per_phase = min(work, isqrt(capacity**3))
    full_phases = (work - 1) // updates_per_phase
    return max(compulsory, 2 * capacity * full_phases)


def tiled_trace(program: Gemm, block: int) -> Iterator[Move | Update]:
    """Hold a C tile; load one A column segment and B row segment per k."""
    if block < 1:
        raise ValueError("block width must be positive")
    for i0 in range(0, program.rows, block):
        rows = range(i0, min(i0 + block, program.rows))
        for j0 in range(0, program.cols, block):
            cols = range(j0, min(j0 + block, program.cols))
            for k in range(program.depth):
                panel = [Word("A", i, k) for i in rows] + [Word("B", k, j) for j in cols]
                for word in panel:
                    yield Move("load", word)
                for i in rows:
                    for j in cols:
                        yield Update(i, j, k)
                for word in panel:
                    yield Move("drop", word)
            for i in rows:
                for j in cols:
                    dest = Word("C", i, j)
                    yield Move("store", dest)
                    yield Move("drop", dest)

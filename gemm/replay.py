"""Execute an addressed GEMM trace on concrete inputs in two-level memory.

The slow and fast copies are tracked by word. Reduction progress is tracked
separately so that using a stale or missing partial sum cannot pass just
because the eventual numerical output happens to be correct.
"""

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from contractions import replay as dense
from contractions.model import Move as DenseMove
from contractions.model import Point, Word

from .model import Gemm, Move, Update


@dataclass(frozen=True)
class Replay:
    """Final matrix, slow-memory reads and writes, and peak fast words."""

    output: list[list[int]]
    reads: int
    writes: int
    peak: int


def replay(
    program: Gemm,
    a: Sequence[Sequence[int]],
    b: Sequence[Sequence[int]],
    capacity: int,
    trace: Iterable[Move | Update],
) -> Replay:
    """Return the product and I/O observed for ``trace`` at the given capacity.

    Capacity is in scalar words. Inputs start in slow memory; the first
    update creates its zero accumulator for free. A store leaves a resident
    copy. Raise ValueError on invalid shapes, moves, capacity, update order,
    or missing final stores.

    Supply each input in its declared axis order (e.g. n-by-d for ``jk``).
    The returned matrix is indexed by the logical output pair (i,j).

    >>> from gemm.exact import compulsory_trace
    >>> order = (Update(0, 0, 0), Update(0, 0, 1))
    >>> replay(Gemm(1, 1, 2), [[2, -3]], [[4], [5]], 3, compulsory_trace(order))
    Replay(output=[[-7]], reads=4, writes=1, peak=3)

    >>> from gemm.model import Access, GemmStatement
    >>> from gemm.soap import tiled_trace
    >>> p = Gemm(1, 3, 2, GemmStatement(right=Access("T", "jk")))
    >>> replay(p, [[2, -1]], [[4, 1], [3, 6], [0, -2]], 3, tiled_trace(p, 1))
    Replay(output=[[7, 0, 2]], reads=12, writes=3, peak=3)
    """
    s = program.statement

    def addressed():
        for op in trace:
            if isinstance(op, Update):
                yield Point(s.output.name, tuple(op))
            else:
                yield DenseMove(op.action, Word(op.word.array, (op.word.row, op.word.col)))

    result = dense.replay(program.program, {s.left.name: a, s.right.name: b}, capacity, addressed())
    output = result.outputs[s.output.name]
    if s.output.axes == "ji":
        output = [list(row) for row in zip(*output)]
    return Replay(output, result.reads, result.writes, result.peak)

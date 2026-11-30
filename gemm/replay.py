"""Execute an addressed GEMM trace on concrete inputs in two-level memory.

The slow and fast copies are tracked by word. Reduction progress is tracked
separately so that using a stale or missing partial sum cannot pass just
because the eventual numerical output happens to be correct.
"""

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from .model import Gemm, Move, Update, Word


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
    if capacity < 0:
        raise ValueError("negative capacity")
    slow: dict[Word, int] = {}
    left_tensor, right_tensor, _ = program.tensors
    for tensor, matrix in ((left_tensor, a), (right_tensor, b)):
        rows, cols = tensor.shape
        if len(matrix) != rows or any(len(row) != cols for row in matrix):
            raise ValueError(f"wrong shape for {tensor.name}: expected {tensor.shape}")
        for i, row in enumerate(matrix):
            for j, value in enumerate(row):
                slow[Word(tensor.name, i, j)] = value

    fast: dict[Word, int] = {}
    progress = dict.fromkeys(program.outputs(), 0)
    reads = writes = peak = 0
    for op in trace:
        if isinstance(op, Update):
            if not program.contains(op) or progress[op.i, op.j] != op.k:
                raise ValueError(f"out-of-domain or out-of-order update: {op}")
            left, right, dest = program.statement.words(op)
            if left not in fast or right not in fast:
                raise ValueError(f"nonresident operand: {op}")
            if op.k == 0:
                fast[dest] = 0
            elif dest not in fast:
                raise ValueError(f"nonresident accumulator: {op}")
            fast[dest] += fast[left] * fast[right]
            slow.pop(dest, None)  # An older stored version cannot be reloaded.
            progress[op.i, op.j] += 1
        elif op.action == "load":
            if op.word not in slow or op.word in fast:
                raise ValueError(f"invalid load: {op.word}")
            fast[op.word] = slow[op.word]
            reads += 1
        elif op.action == "store":
            if op.word not in fast:
                raise ValueError(f"cannot store absent word: {op.word}")
            slow[op.word] = fast[op.word]
            writes += 1
        elif op.action == "drop":
            if op.word not in fast or op.word not in slow:
                raise ValueError(f"cannot drop an absent or unsaved word: {op.word}")
            del fast[op.word]
        else:
            raise ValueError(f"unknown move: {op}")
        peak = max(peak, len(fast))
        if peak > capacity:
            raise ValueError(f"capacity {capacity} exceeded at {op}")

    output = [[] for _ in range(program.rows)]
    for (i, j), steps in progress.items():
        dest = program.statement.output.word(Update(i, j, 0))
        if steps != program.depth or dest not in slow:
            raise ValueError(f"unfinished or unstored output {dest}")
        output[i].append(slow[dest])
    return Replay(output, reads, writes, peak)

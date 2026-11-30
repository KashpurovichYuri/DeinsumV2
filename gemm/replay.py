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

    >>> from gemm.exact import compulsory_trace
    >>> order = (Update(0, 0, 0), Update(0, 0, 1))
    >>> replay(Gemm(1, 1, 2), [[2, -3]], [[4], [5]], 3, compulsory_trace(order))
    Replay(output=[[-7]], reads=4, writes=1, peak=3)
    """
    if capacity < 0:
        raise ValueError("negative capacity")
    slow: dict[Word, int] = {}
    for name, matrix, rows, cols in (
        ("A", a, program.rows, program.depth),
        ("B", b, program.depth, program.cols),
    ):
        if len(matrix) != rows or any(len(row) != cols for row in matrix):
            raise ValueError(f"wrong shape for {name}")
        for i, row in enumerate(matrix):
            for j, value in enumerate(row):
                slow[Word(name, i, j)] = value

    fast: dict[Word, int] = {}
    progress = dict.fromkeys(program.outputs(), 0)
    reads = writes = peak = 0
    for op in trace:
        if isinstance(op, Update):
            if not program.contains(op) or progress[op.i, op.j] != op.k:
                raise ValueError(f"out-of-domain or out-of-order update: {op}")
            left, right, dest = op.words()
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

    for (i, j), steps in progress.items():
        if steps != program.depth or Word("C", i, j) not in slow:
            raise ValueError(f"unfinished or unstored output C[{i},{j}]")
    output = [[slow[Word("C", i, j)] for j in range(program.cols)] for i in range(program.rows)]
    return Replay(output, reads, writes, peak)

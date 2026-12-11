"""Independently execute an addressed trace, checking values, dependencies and memory.

Inputs are nested sequences in tensor-axis order (a scalar for a rank-zero
tensor). Results use the same order. A store preserves the fast copy; a
subsequent update invalidates the slow copy. There is no implicit spilling.
"""

from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

from .model import Move, Point, Program, Word

Values = int | Sequence["Values"]


@dataclass(frozen=True)
class Replay:
    """Report outputs in declared tensor axis order and memory counts in scalar words.

    >>> Replay({"dot": -7}, reads=4, writes=1, peak=3).traffic
    5
    """
    outputs: dict[str, Values]
    reads: int
    writes: int
    peak: int

    @property
    def traffic(self) -> int:
        """Return total scalar reads plus writes."""
        return self.reads + self.writes


def _input_words(name, shape, values, prefix=()):
    """Walk values in declared axis order and reject a mismatched input shape."""
    if len(prefix) == len(shape):
        if hasattr(values, "__len__"):
            raise ValueError(f"wrong shape for {name}: expected {shape}")
        yield Word(name, prefix), values
        return
    if not hasattr(values, "__len__") or len(values) != shape[len(prefix)]:
        raise ValueError(f"wrong shape for {name}: expected {shape}")
    for i, part in enumerate(values):
        yield from _input_words(name, shape, part, (*prefix, i))


def _output_values(name, shape, slow, prefix=()):
    """Reconstruct a final tensor from its stored words."""
    if len(prefix) == len(shape):
        word = Word(name, prefix)
        if word not in slow:
            raise ValueError(f"unfinished or unstored output {word}")
        return slow[word]
    return [_output_values(name, shape, slow, (*prefix, i)) for i in range(shape[len(prefix)])]


def replay(program: Program, inputs: Mapping[str, Values], capacity: int, trace: Iterable[Point | Move]) -> Replay:
    """Replay one schedule in scalar words or raise ValueError on its first illegality.

    >>> from deinsum import fusion
    >>> from .schedules import emit_moves_for_grouped_updates
    >>> p = fusion(1, 1, 1)
    >>> order = [Point("h", (0, 0, 0)), Point("y", (0, 0))]
    >>> replay(p, {"T": [[[2]]], "v": [-3], "w": [5]}, 3, emit_moves_for_grouped_updates(p, [order]))
    Replay(outputs={'y': [-30]}, reads=3, writes=1, peak=3)
    """
    if type(capacity) is not int or capacity < 0:
        raise ValueError("capacity must be a nonnegative number of scalar words")
    if set(inputs) != set(program.inputs):
        raise ValueError(f"expected inputs {program.inputs}")
    slow = {}
    for name, values in inputs.items():
        slow.update(_input_words(name, program.tensors[name].shape, values))
    fast = {}
    progress = Counter()
    consumed = Counter()
    updates = reads = writes = peak = 0
    for op in trace:
        if isinstance(op, Move):
            program.validate_word(op.word)
        if isinstance(op, Point):
            left, right, dest = program.words(op)
            step = program.reduction_step(op)
            if progress[dest] != step:
                raise ValueError(f"out-of-order or repeated update: {op}")
            for operand in (left, right):
                if operand.array in program.statements:
                    if progress[operand] != program.reduction_lengths[operand.array]:
                        raise ValueError(f"out-of-order read of unfinished {operand}: {op}")
                    consumed[operand] += 1
            if left not in fast or right not in fast:
                raise ValueError(f"nonresident operand: {op}")
            if step == 0:
                fast[dest] = 0
            elif dest not in fast:
                raise ValueError(f"nonresident accumulator: {op}")
            fast[dest] += fast[left] * fast[right]
            slow.pop(dest, None)
            progress[dest] += 1
            updates += 1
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
            w = op.word
            if w not in fast:
                raise ValueError(f"cannot drop absent word: {w}")
            if w not in slow and (w.array in program.outputs or progress[w] != program.reduction_lengths[w.array]
                                  or consumed[w] != program.uses_per_word.get(w.array, 0)):
                raise ValueError(f"cannot drop unsaved live word: {w}")
            del fast[w]
        else:
            raise ValueError(f"unknown move: {op}")
        peak = max(peak, len(fast))
        if peak > capacity:
            raise ValueError(f"capacity {capacity} exceeded at {op}")
    if updates != program.work:
        raise ValueError("unfinished program")
    outputs = {n: _output_values(n, program.tensors[n].shape, slow) for n in program.outputs}
    return Replay(outputs, reads, writes, peak)

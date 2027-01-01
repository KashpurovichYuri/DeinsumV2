"""Check physical-buffer schedules over repeated assignments, without sweep barriers.

Versions are source words or producing SweepPoints. The independent
ledger records every prescribed writer and reader before replay, so an
overwrite may not destroy a version whose readers have not run. Strict
compute-once execution only; a separate version-copy model could relax it.
"""

from collections import Counter
from collections.abc import Iterable, Mapping
from itertools import product

from .model import Move, Word
from .replay import Replay, _input_words, _stored_values
from .sweeps import RepeatedAssignments, SweepPoint


def _shapes(program):
    """Collect the physical buffer shapes across the period."""
    return {name: tensor.shape for p in program.period for name, tensor in p.tensors.items()}


def _ledger(program):
    """Build the canonical source and overwrite dependencies in one pass."""
    records, last, pending = {}, {}, Counter()
    for update in program.points():
        p = program.period[update.sweep % len(program.period)]
        *operands, dest = p.words(update.point)
        sources = tuple(last.get(w, w) for w in operands)
        pending.update(sources)
        records[update] = (operands, dest, sources, last.get(dest, dest))
        last[dest] = update
    final = {w: v for w, v in last.items() if w.array in program.outputs}
    return records, pending, final


def replay_sweeps(program: RepeatedAssignments, inputs: Mapping | None, capacity: int,
                  trace: Iterable[Move | SweepPoint]) -> Replay:
    """Replay one strict physical-buffer trace and count scalar transfers.

    Both source values and anti-dependencies (earlier readers of an
    overwritten version) must be satisfied. No implicit load, store or
    recomputation is allowed. With no inputs only versions are checked.

    >>> from deinsum import jacobi1d
    >>> p = jacobi1d(5, 2)
    >>> replay_sweeps(p, None, 10, trace_sweeps(p, 10))
    Replay(outputs=None, reads=7, writes=3, peak=10, updates=12)
    """
    if type(capacity) is not int or capacity < 1:
        raise ValueError("capacity must be a positive integer")
    shapes = _shapes(program)
    if inputs is not None and set(inputs) != set(shapes):
        raise ValueError("supply every physical buffer's initial values")
    slow = {}
    for name, shape in shapes.items():
        entries = ((Word(name, i), 0) for i in product(*(range(n) for n in shape))) if inputs is None else _input_words(name, shape, inputs[name])
        slow.update((w, (w, v)) for w, v in entries)
    records, pending, final = _ledger(program)
    fast, latest, done = {}, {}, set()
    reads = writes = peak = 0
    for op in trace:
        if isinstance(op, Move):
            w = op.word
            if op.action == "load":
                if w not in slow or w in fast:
                    raise ValueError(f"invalid sweep load: {w}")
                fast[w] = slow[w]
                reads += 1
            elif op.action == "store":
                if w not in fast:
                    raise ValueError(f"cannot store absent word: {w}")
                slow[w] = fast[w]
                writes += 1
            elif op.action == "drop":
                if w not in fast:
                    raise ValueError(f"cannot drop absent word: {w}")
                version = fast[w][0]
                if (pending[version] or final.get(w) == version) and (w not in slow or slow[w][0] != version):
                    raise ValueError(f"cannot drop unsaved live version: {w}")
                del fast[w]
            else:
                raise ValueError(f"unknown move: {op}")
        elif isinstance(op, SweepPoint) and op in records:
            if op in done:
                raise ValueError(f"repeated sweep update: {op}")
            operands, dest, sources, prior = records[op]
            if latest.get(dest, dest) != prior:
                raise ValueError(f"out-of-order physical writer: {op}")
            if pending[prior]:
                raise ValueError(f"overwrite before earlier readers: {op}")
            for w, source in zip(operands, sources):
                if w not in fast or fast[w][0] != source:
                    raise ValueError(f"nonresident or incorrect source version: {op}, {w}")
            value = 0 if inputs is None else program.period[op.sweep % len(program.period)].statement(op.point.statement).function(*(fast[w][1] for w in operands))
            for source in sources:
                pending[source] -= 1
            latest[dest] = op
            fast[dest] = (op, value)
            slow.pop(dest, None)
            done.add(op)
        else:
            raise ValueError(f"unknown sweep operation: {op}")
        peak = max(peak, len(fast))
        if peak > capacity:
            raise ValueError(f"capacity {capacity} exceeded at {op}")
    if len(done) != len(records):
        raise ValueError("unfinished repeated assignment")
    if any(w not in slow or slow[w][0] != version for w, version in final.items()):
        raise ValueError("unstored final output version")
    outputs = None if inputs is None else {name: _stored_values(name, shapes[name], {w: v for w, (_, v) in slow.items()}) for name in program.outputs}
    return Replay(outputs, reads, writes, peak, len(done))


def trace_sweeps(program: RepeatedAssignments, capacity: int,
                 order: Iterable[SweepPoint] | None = None) -> Iterable[Move | SweepPoint]:
    """Emit an explicit conservative retained/evicted schedule for an order.

    Store an evicted dirty slot, retain available words across sweeps,
    and store final dirty output slots. The caller checks an alternative
    update order with replay_sweeps; the generator does not justify it.
    """
    if type(capacity) is not int or capacity < 1:
        raise ValueError("capacity must be a positive integer")
    resident, dirty = {}, set()
    for update in program.points() if order is None else order:
        p = program.period[update.sweep % len(program.period)]
        *operands, dest = p.words(update.point)
        needed = set(operands) | {dest}
        if len(needed) > capacity:
            raise ValueError("one stencil update does not fit")
        while len(resident.keys() | needed) > capacity:
            w = next(w for w in resident if w not in needed)
            if w in dirty:
                yield Move("store", w)
                dirty.remove(w)
            yield Move("drop", w)
            del resident[w]
        for w in operands:
            if w not in resident:
                yield Move("load", w)
                resident[w] = None
        yield update
        resident[dest] = None
        dirty.add(dest)
    for w in resident:
        if w in dirty and w.array in program.outputs:
            yield Move("store", w)

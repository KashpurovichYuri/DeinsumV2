"""Strict physical-memory replay of the finite multiwriter source graph.

There is one physical slot per word in each memory. A store preserves the
current version; a write invalidates the previous slow copy. The checker
enforces source, write order and anti-dependencies, independently of the
trace generator. No repeated vertices or multiple simultaneous versions.
"""

from collections import Counter
from collections.abc import Iterable, Mapping
from itertools import product
from math import prod

from .model import Move, Point, Word
from .ordered import OrderedProgram, Version, compile_versions
from .replay import Replay, _input_words, _stored_values


def _pending(ledger):
    """Count all prescribed reads, including repeated operand slots."""
    return Counter(v for record in ledger.records.values() for v in record.reads if v is not None)


def _capacity(capacity):
    """Require positive integral physical capacity."""
    if type(capacity) is not int or capacity<1:
        raise ValueError("capacity must be a positive integer")


def replay_ordered(program: OrderedProgram, inputs: Mapping | None, capacity: int,
                   trace: Iterable[Point | Move]) -> Replay:
    """Check and count a strict physical trace over independently named writers.

    Each update must execute once, read its prescribed sources and follow
    the prior physical writer. All other readers of that prior version
    must finish before it is overwritten. No implicit transfer is allowed.
    """
    _capacity(capacity)
    ledger = compile_versions(program)
    if inputs is not None and set(inputs)!=set(program.inputs):
        raise ValueError("supply the declared initial arrays")
    slow = {}
    for name in program.inputs:
        shape = program.shapes[name]
        entries = (((Word(name,i),0) for i in product(*(range(n) for n in shape)))
                   if inputs is None else _input_words(name,shape,inputs[name]))
        slow.update((w,(Version(w),value)) for w,value in entries)
    pending = _pending(ledger)
    fast,latest,done = {},{},set()
    reads = writes = peak = 0
    at_peak, peak_at = (),None
    for op in trace:
        if isinstance(op,Move):
            word = op.word
            if op.action=="load":
                if word not in slow or word in fast:
                    raise ValueError(f"invalid ordered load: {word}")
                fast[word] = slow[word]
                reads += 1
            elif op.action=="store":
                if word not in fast:
                    raise ValueError(f"cannot store absent word: {word}")
                slow[word] = fast[word]
                writes += 1
            elif op.action=="drop":
                if word not in fast:
                    raise ValueError(f"cannot drop absent word: {word}")
                version = fast[word][0]
                if ((pending[version] or ledger.final.get(word)==version) and
                        (word not in slow or slow[word][0]!=version)):
                    raise ValueError(f"cannot drop unsaved live version: {word}")
                del fast[word]
            else:
                raise ValueError(f"unknown move: {op}")
        elif isinstance(op,Point) and op in ledger.records:
            if op in done:
                raise ValueError(f"repeated ordered update: {op}")
            record = ledger.records[op]
            dest = record.output.word
            before = latest.get(dest,Version(dest) if dest.array in program.inputs else None)
            if before!=record.prior:
                raise ValueError(f"out-of-order physical writer: {op}")
            consumed = Counter(v for v in record.reads if v is not None)
            if before is not None and pending[before]>consumed[before]:
                raise ValueError(f"overwrite before earlier readers: {op}")
            values = []
            for source in record.reads:
                if source is None:
                    values.append(0)
                elif source.word not in fast or fast[source.word][0]!=source:
                    raise ValueError(f"nonresident or incorrect source version: {op}, {source}")
                else:
                    values.append(fast[source.word][1])
            if len(fast.keys()|{dest})>capacity:
                raise ValueError(f"capacity {capacity} exceeded at {op}")
            statement = program.statements[op.statement]
            value = 0
            if inputs is not None:
                value = (values[-1]+prod(values[:-1]) if statement.function is None
                         else statement.function(*values))
            pending.subtract(consumed)
            latest[dest] = record.output
            fast[dest] = record.output,value
            slow.pop(dest,None)
            done.add(op)
        else:
            raise ValueError(f"unknown ordered operation: {op}")
        if len(fast)>peak:
            peak = len(fast)
            at_peak, peak_at = tuple(sorted(fast,key=lambda w:(w.array,w.indices))),op
        if peak>capacity:
            raise ValueError(f"capacity {capacity} exceeded at {op}")
    if len(done)!=len(ledger.records):
        raise ValueError("unfinished ordered program")
    if any(w not in slow or slow[w][0]!=v for w,v in ledger.final.items()):
        raise ValueError("unstored final output version")
    outputs = None
    if inputs is not None:
        stored = {w:value for w,(_,value) in slow.items()}
        outputs = {n:_stored_values(n,program.shapes[n],stored) for n in program.outputs}
    return Replay(outputs,reads,writes,peak,len(done),at_peak,peak_at)


def trace_ordered(program: OrderedProgram, capacity: int, *,
                  order: Iterable[Point] | None = None) -> Iterable[Move | Point]:
    """Emit a conservative retained/evicted trace for the given update order.

    Retain physical words across statement boundaries, spill dirty live
    values only when evicted, and store requested final versions. This
    is a reference lowering, not a tile optimizer. Alternative orders
    have no legality claim until replayed.
    """
    _capacity(capacity)
    ledger = compile_versions(program)
    pending = _pending(ledger)
    resident,dirty = {},set()
    for point in ledger.records if order is None else order:
        record = ledger.records.get(point)
        if record is None:
            raise ValueError(f"unknown ordered point: {point}")
        operands = tuple(dict.fromkeys(v.word for v in record.reads if v is not None))
        dest = record.output.word
        needed = set(operands)|{dest}
        if len(needed)>capacity:
            raise ValueError(f"one ordered update does not fit: {point}")
        while len(resident.keys()|needed)>capacity:
            word = next(w for w in resident if w not in needed)
            version = resident[word]
            if word in dirty:
                if pending[version] or ledger.final.get(word)==version:
                    yield Move("store",word)
                dirty.remove(word)
            yield Move("drop",word)
            del resident[word]
        for word in operands:
            if word not in resident:
                yield Move("load",word)
                resident[word] = next(v for v in record.reads if v is not None and v.word==word)
        yield point
        pending.subtract(v for v in record.reads if v is not None)
        resident[dest] = record.output
        dirty.add(dest)
    for word,version in resident.items():
        if word in dirty and ledger.final.get(word)==version:
            yield Move("store",word)

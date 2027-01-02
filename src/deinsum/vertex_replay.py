"""Replay a fixed version CDAG with repeated vertices and separate red slots.

A blue pebble is a stored logical version; a red pebble is one resident
version. Computing a new vertex requires a separate output slot while
all predecessor vertices are resident. All declared points must execute
at least once, and requested final versions must be blue at completion.
This is not physical in-place replay or reassociation.
"""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from itertools import product
from math import prod
from typing import Literal, NamedTuple

from .model import Move, Point, Word
from .ordered import OrderedProgram, Version, compile_versions
from .replay import _input_words, _stored_values


class VertexMove(NamedTuple):
    """Transfer or release a logical version, not its physical address."""
    action: Literal["load", "store", "drop"]
    version: Version


@dataclass(frozen=True)
class Occurrence:
    """Record an executed vertex and its actual producing occurrences."""
    position: int
    point: Point
    sources: tuple[int,...]


@dataclass(frozen=True)
class VertexReplay:
    """Report version-pebble traffic and completed-output causal ancestry."""
    outputs: dict | None
    reads: int
    writes: int
    peak: int
    occurrences: tuple[Occurrence,...]
    final_occurrences: tuple[int,...]

    @property
    def traffic(self) -> int:
        """Count red/blue scalar transfers."""
        return self.reads+self.writes

    @property
    def updates(self) -> int:
        """Count executed vertices, including repeated occurrences."""
        return len(self.occurrences)

    @property
    def ancestry(self) -> frozenset[int]:
        """Return actual ancestors of the final stored occurrences.

        Distinct final stores can use different occurrences of one
        logical vertex. This is not automatically a compute-once set.
        """
        by_position = {o.position:o for o in self.occurrences}
        seen, todo = set(),list(self.final_occurrences)
        while todo:
            position = todo.pop()
            if position not in seen:
                seen.add(position)
                todo.extend(by_position[position].sources)
        return frozenset(seen)


def replay_vertices(program: OrderedProgram, inputs: Mapping | None, capacity: int,
                    trace: Iterable[Point | VertexMove]) -> VertexReplay:
    """Check a fixed-CDAG trace, permitting recomputation of every update.

    An initial input retains its blue pebble; a dropped new vertex can
    be recreated from its exact predecessors. Recomputing an already
    resident vertex is refused as redundant: drop it first. Stores and
    loads carry the occurrence identity of the saved value. No implicit
    overwrite or transfer is performed.
    """
    if type(capacity) is not int or capacity<1:
        raise ValueError("capacity must be a positive integer")
    ledger = compile_versions(program)
    if inputs is not None and set(inputs)!=set(program.inputs):
        raise ValueError("supply the declared initial arrays")
    blue = {}
    for name in program.inputs:
        shape = program.shapes[name]
        entries = (((Word(name,i),0) for i in product(*(range(n) for n in shape)))
                   if inputs is None else _input_words(name,shape,inputs[name]))
        blue.update((Version(w),(value,None)) for w,value in entries)
    red, executed, occurrences = {},set(),[]
    reads = writes = peak = 0
    for position,op in enumerate(trace):
        if isinstance(op,VertexMove):
            v = op.version
            if op.action=="load":
                if v not in blue or v in red:
                    raise ValueError(f"invalid vertex load: {v}")
                red[v] = blue[v]
                reads += 1
            elif op.action=="store":
                if v not in red:
                    raise ValueError(f"cannot store absent vertex: {v}")
                blue[v] = red[v]
                writes += 1
            elif op.action=="drop":
                if v not in red:
                    raise ValueError(f"cannot drop absent vertex: {v}")
                del red[v]
            else:
                raise ValueError(f"unknown vertex move: {op}")
        elif isinstance(op,Point) and op in ledger.records:
            record = ledger.records[op]
            if record.output in red:
                raise ValueError(f"vertex already resident: {op}")
            if any(v is not None and v not in red for v in record.reads):
                raise ValueError(f"missing exact predecessor vertex: {op}")
            if len(red)+1>capacity:
                raise ValueError(f"capacity {capacity} exceeded at vertex {op}")
            args = [0 if v is None else red[v][0] for v in record.reads]
            parents = tuple(red[v][1] for v in record.reads if v is not None and red[v][1] is not None)
            statement = program.statement(op.statement)
            value = 0
            if inputs is not None:
                value = args[-1]+prod(args[:-1]) if statement.function is None else statement.function(*args)
            red[record.output] = value,position
            occurrences.append(Occurrence(position,op,parents))
            executed.add(op)
        else:
            raise ValueError(f"unknown vertex operation: {op}")
        peak = max(peak,len(red))
        if peak>capacity:
            raise ValueError(f"capacity {capacity} exceeded at {op}")
    if executed!=ledger.records.keys():
        raise ValueError("unfinished declared vertex work")
    if any(v not in blue for v in ledger.final.values()):
        raise ValueError("unstored final vertex")
    outputs = None
    if inputs is not None:
        stored = {v.word:value for v,(value,_) in blue.items() if v.writer is None}
        stored.update((w,blue[v][0]) for w,v in ledger.final.items())
        outputs = {n:_stored_values(n,program.shapes[n],stored) for n in program.outputs}
    finals = tuple(blue[v][1] for v in ledger.final.values())
    return VertexReplay(outputs,reads,writes,peak,tuple(occurrences),finals)


def lift_physical_trace(program: OrderedProgram, trace: Iterable[Point | Move]):
    """Translate a legal strict physical trace to version moves.

    Preserve transfers and add an explicit release of the overwritten red
    version after each computation (at most one additional red slot).
    The caller must replay the original and translated traces separately.
    """
    ledger = compile_versions(program)
    resident, saved = {},{}
    for op in trace:
        if isinstance(op,Move):
            word = op.word
            if op.action=="load":
                version = saved.get(word,Version(word))
                resident[word] = version
            elif op.action=="store":
                version = saved[word] = resident[word]
            elif op.action=="drop":
                version = resident.pop(word)
            else:
                raise ValueError(f"unknown physical move: {op}")
            yield VertexMove(op.action,version)
        elif isinstance(op,Point) and op in ledger.records:
            record = ledger.records[op]
            dest = record.output.word
            previous = resident.get(dest)
            yield op
            if previous is not None:
                yield VertexMove("drop",previous)
            resident[dest] = record.output
        else:
            raise ValueError(f"unknown physical operation: {op}")

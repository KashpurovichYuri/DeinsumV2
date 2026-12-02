"""Turn a proposed finite order into explicit loads, stores and releases."""

from collections import Counter
from collections.abc import Iterable, Iterator, Mapping
from typing import TypeVar

from .model import Move, Point, Program, Word
from .replay import Replay, Values, replay

Parameter = TypeVar("Parameter")


def ordered_trace(
    program: Program, groups: Iterable[Iterable[Point]], preload: Iterable[Word] = (),
) -> Iterator[Move | Point]:
    """Use each group's words from first to last touch; release them before the next group.

    The caller supplies a complete legal order split into consecutive groups.
    At a split, store dirty words still required later; a single group attains
    compulsory traffic. Optional first-group input preloads can increase peak.
    Replay independently checks the generated moves, order and capacity.

    >>> from .examples import two_stage
    >>> p = two_stage(1, 1, 1)
    >>> trace = list(ordered_trace(p, [p.points("h"), p.points("y")]))
    >>> [x.action for x in trace if isinstance(x, Move) and x.word.array == "h"]
    ['store', 'drop', 'load', 'drop']
    """
    groups = [tuple(group) for group in groups]
    touches = [Counter(w for point in group for w in program.words(point)) for group in groups]
    future = Counter()
    for group_touches in touches:
        future.update(group_touches)
    resident = set()
    dirty = set()
    for w in preload:
        if w.array not in program.inputs or not touches or w not in touches[0] or w in resident:
            raise ValueError("preload requires a distinct input used in the first group")
        yield Move("load", w)
        resident.add(w)
    for group, remaining in zip(groups, touches):
        for point in group:
            left, right, dest = program.words(point)
            needs = [left, right]
            if point != program.producer(dest, 0):
                needs.append(dest)
            for w in needs:
                if w not in resident:
                    yield Move("load", w)
                    resident.add(w)
            yield point
            resident.add(dest)
            dirty.add(dest)
            for w in (left, right, dest):
                remaining[w] -= 1
                future[w] -= 1
                if remaining[w] == 0:
                    if w in dirty and (future[w] or w.array in program.outputs):
                        yield Move("store", w)
                    yield Move("drop", w)
                    resident.remove(w)
                    dirty.discard(w)


def choose_parameter(
    program: Program, inputs: Mapping[str, Values], capacity: int,
    candidates: Iterable[tuple[Parameter, Iterable[Move | Point]]],
) -> tuple[Parameter, Replay] | None:
    """Choose the least-traffic feasible trace among the supplied finite candidates.

    Capacity and traffic are in scalar words. Replay each entire trace: an
    illegal trace raises ValueError even when it would exceed the requested
    capacity. Prefer lower peak on a traffic tie, then the first candidate.
    Return None if none fits. The parameter identifies the reproducible trace.

    >>> from .examples import two_stage, materialized, fused
    >>> p = two_stage(2, 2, 2)
    >>> data = {"T": [[[1, 2], [3, 4]], [[5, 6], [7, 8]]], "v": [2, -1], "w": [3, -2]}
    >>> choose_parameter(p, data, 4, [("materialized", materialized(p)), ("fused", fused(p))])
    ('materialized', Replay(outputs={'y': [-4, 0]}, reads=16, writes=6, peak=4))
    """
    if type(capacity) is not int or capacity < 0:
        raise ValueError("capacity must be a nonnegative number of scalar words")
    all_words = sum(tensor.size for tensor in program.tensors.values())
    best = None
    best_cost = None
    for parameter, trace in candidates:
        result = replay(program, inputs, all_words, trace)
        cost = (result.reads + result.writes, result.peak)
        if result.peak <= capacity and (best_cost is None or cost < best_cost):
            best, best_cost = (parameter, result), cost
    return best

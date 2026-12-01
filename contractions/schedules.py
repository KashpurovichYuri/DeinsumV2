"""Turn a proposed finite order into explicit loads, stores and releases."""

from collections import Counter
from collections.abc import Iterable, Iterator

from .model import Move, Point, Program, Word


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

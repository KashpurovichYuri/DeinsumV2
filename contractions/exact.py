"""Minimize fast words at compulsory traffic for tiny ordered programs.

An order touches each address from first operand use or accumulator creation
through last use, inclusive. With no spare transfers, these lifetimes cannot
be interrupted. For a prefix, an address crosses the cut iff it was touched
and has a remaining touch. The completed point *set* thus determines all
crossing words and all ready successors, irrespective of prefix order.
"""

from dataclasses import dataclass
from functools import cache

from .model import Point, Program


@dataclass(frozen=True)
class Threshold:
    capacity: int
    order: tuple[Point, ...]
    legal_orders: int


def search_threshold(program: Program) -> Threshold:
    """Find a minimum-peak order and count all legal orders by prefix-set recursion.

    Enumerates reachable sets, exponential in the scalar work; tiny domains only.
    The witness uses a single group with no preloads in ``ordered_trace``.

    >>> from .examples import two_stage
    >>> result = search_threshold(two_stage(1, 1, 1))
    >>> result.capacity, result.legal_orders, result.order
    (3, 1, (Point(statement='h', indices=(0, 0, 0)), Point(statement='y', indices=(0, 0))))
    """
    points = [point for name in program.statements for point in program.points(name)]
    bits = {point: 1 << i for i, point in enumerate(points)}
    parents = []
    touches = {}
    words = []
    for point in points:
        predecessors = {p for p in program.sources(point) if isinstance(p, Point)}
        parents.append(sum(bits[p] for p in predecessors))
        addresses = set(program.words(point))
        words.append(addresses)
        for w in addresses:
            touches[w] = touches.get(w, 0) | bits[point]

    full = (1 << len(points)) - 1

    @cache
    def visit(done: int) -> tuple[int, int, int]:
        if done == full:
            return 0, 1, -1
        live = {w for w, mask in touches.items() if mask & done and mask & ~done}
        best = len(touches) + 1
        count = 0
        choice = -1
        for i, point in enumerate(points):
            bit = bits[point]
            if bit & done or parents[i] & ~done:
                continue
            later_peak, later_count, _ = visit(done | bit)
            peak = max(len(live | words[i]), later_peak)
            count += later_count
            if peak < best:
                best, choice = peak, i
        return best, count, choice

    capacity, legal_orders, _ = visit(0)
    done = 0
    order = []
    while done != full:
        point = points[visit(done)[2]]
        order.append(point)
        done |= bits[point]
    return Threshold(capacity, tuple(order), legal_orders)

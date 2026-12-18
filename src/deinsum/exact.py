"""Minimize fast words at compulsory traffic for tiny ordered programs.

An order touches each address from first operand use or accumulator creation
through last use, inclusive. With no spare transfers, these lifetimes cannot
be interrupted. For a prefix, an address crosses the cut iff it was touched
and has a remaining touch. The completed point *set* thus determines all
crossing words and all ready successors, irrespective of prefix order.

Every order here is strict: each point runs once, as under
``recomputation=False``. Its trace is also legal under the default rule. The
compulsory-traffic threshold is the same under both rules when every
intermediate word feeds at most one consumer update, which
``each_intermediate_feeds_one_consumer`` tests: at that traffic no
intermediate is stored or loaded. Keeping the pass that supplies each retained
reader, or one complete pass for an unread word, gives a strict trace of the
same traffic and no larger peak (research note 4, Theorem 3). A word that
several updates read can be made again between them, and permission can then
lower the threshold; a least traffic at any other capacity is not necessarily
a minimum under the default rule either.
"""

from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass
from functools import cache
from itertools import accumulate

from .model import Point, Program, Word


@dataclass(frozen=True)
class Threshold:
    """Report the strict least capacity in scalar words, an attaining order and the count of legal orders.

    ``legal_orders`` counts scalar update orders, not memory moves. Emit moves
    for the attaining order and replay them at the reported capacity:

    >>> from deinsum import emit_moves_for_grouped_updates, gemm, replay
    >>> p = gemm(1, 1, 2)
    >>> result = min_capacity_at_compulsory_traffic(p)
    >>> trace = emit_moves_for_grouped_updates(p, [result.order])
    >>> run = replay(p, {"A": [[2, -3]], "B": [[4], [5]]}, result.capacity, trace)
    >>> result.legal_orders, run.peak, run.traffic, run.outputs
    (1, 3, 5, {'C': [[-7]]})
    """
    capacity: int
    order: tuple[Point, ...]
    legal_orders: int


def min_capacity_at_compulsory_traffic(program: Program) -> Threshold:
    """Find a minimum-peak order and count all legal orders by prefix-set recursion.

    Enumerates reachable sets, exponential in the scalar work; tiny domains only.
    The witness uses a single group with no preloads in ``emit_moves_for_grouped_updates``.
    The threshold is the same under the default rule when ``each_intermediate_feeds_one_consumer``
    holds for the program, as the module docstring explains.

    >>> from deinsum import fusion
    >>> result = min_capacity_at_compulsory_traffic(fusion(1, 1, 1))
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
        """Return the least remaining peak, suffix count and first witness point."""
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


def legal_orders(program: Program) -> Iterator[tuple[Point, ...]]:
    """Enumerate all strict orders explicitly, each point once; use only for tiny reference cases.

    >>> from deinsum import gemm
    >>> sum(1 for _ in legal_orders(gemm(1, 2, 2)))
    6
    """
    points = [p for name in program.statements for p in program.points(name)]
    parents = {p: {q for q in program.sources(p) if isinstance(q, Point)} for p in points}
    done = set()
    prefix = []

    def visit():
        """Extend each prefix by every ready update."""
        if len(prefix) == len(points):
            yield tuple(prefix)
            return
        for p in points:
            if p not in done and parents[p] <= done:
                done.add(p)
                prefix.append(p)
                yield from visit()
                prefix.pop()
                done.remove(p)

    yield from visit()


def live_counts(program: Program, order: tuple[Point, ...]) -> tuple[int, ...]:
    """Count inclusive first-to-last address lifetimes in a supplied legal order.

    >>> from deinsum import gemm
    >>> p = gemm(2, 2, 2)
    >>> live_counts(p, tuple(p.points("C")))
    (3, 5, 6, 6, 6, 6, 5, 3)
    """
    first: dict[Word, int] = {}
    last: dict[Word, int] = {}
    for t, point in enumerate(order):
        for word in program.words(point):
            first.setdefault(word, t)
            last[word] = t
    changes = [0] * (len(order) + 1)
    for word, start in first.items():
        changes[start] += 1
        changes[last[word] + 1] -= 1
    return tuple(accumulate(changes[:-1]))


def peak_histogram(program: Program) -> dict[int, int]:
    """Count complete strict orders by peak at compulsory traffic; enumeration is exponential or worse.

    >>> from deinsum import gemm
    >>> peak_histogram(gemm(2, 2, 2))
    {6: 400, 7: 1544, 8: 504, 9: 72}
    """
    counts = Counter(max(live_counts(program, order)) for order in legal_orders(program))
    return dict(sorted(counts.items()))

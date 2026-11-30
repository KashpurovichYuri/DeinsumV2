"""Two finite views of one indexed GEMM statement.

An address-sharing hyperedge groups updates by word. A dependency arrow
identifies a value producer and a consumer. Neither graph describes data
movement: that requires a schedule. Construct the full sharing view only for
small instances; a DAG excerpt needs just its selected updates and neighbors.
"""

from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from typing import NamedTuple

from .model import Gemm, Update, Word


def address_groups(program: Gemm) -> dict[Word, frozenset[Update]]:
    """Group every update by each of its three logical addresses.

    >>> groups = address_groups(Gemm(2, 3, 2))
    >>> sorted(point.j for point in groups[Word("A", 0, 0)])
    [0, 1, 2]
    """
    groups = defaultdict(set)
    for point in program.points():
        for word in program.statement.words(point):
            groups[word].add(point)
    return {word: frozenset(members) for word, members in groups.items()}


class Dependency(NamedTuple):
    """source → consumer carries word's version supplied by source.

    A Word source is an initial value (including an output's free zero);
    an Update source is the particular producer of an accumulator version.
    """

    source: Word | Update
    consumer: Update
    word: Word


@dataclass(frozen=True)
class DagExcerpt:
    """Selected updates and their incident value edges, including boundary edges."""

    updates: frozenset[Update]
    edges: frozenset[Dependency]


def dependency_excerpt(program: Gemm, points: Iterable[Update]) -> DagExcerpt:
    """Include all operands of selected updates and their next reduction use.

    An endpoint outside ``updates`` is an input/zero or an adjacent omitted
    update. Other consumers of unselected inputs are not expanded. No scan
    of the full iteration domain is needed.

    >>> first, second = Update(0, 0, 0), Update(0, 0, 1)
    >>> view = dependency_excerpt(Gemm(2, 2, 2), [first])
    >>> Dependency(first, second, Word("C", 0, 0)) in view.edges
    True
    """
    selected = frozenset(points)
    edges = set()
    for point in selected:
        if not program.contains(point):
            raise ValueError(f"out-of-domain graph vertex: {point}")
        left, right, dest = program.statement.words(point)
        edges.add(Dependency(left, point, left))
        edges.add(Dependency(right, point, right))
        previous = Update(point.i, point.j, point.k - 1) if point.k else dest
        edges.add(Dependency(previous, point, dest))
        if point.k + 1 < program.depth:
            following = Update(point.i, point.j, point.k + 1)
            edges.add(Dependency(point, following, dest))
    return DagExcerpt(selected, frozenset(edges))

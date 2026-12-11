"""Inspect incident value dependencies without expanding the whole scalar domain."""

from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from itertools import product
from typing import NamedTuple

from .model import Point, Program, Word


class Dependency(NamedTuple):
    """Identify the value version delivered to a consumer's logical address."""

    source: Word | Point
    consumer: Point
    word: Word


@dataclass(frozen=True)
class DagExcerpt:
    """Collect selected updates and their incident edges, including external endpoints."""

    updates: frozenset[Point]
    edges: frozenset[Dependency]


def _consumers(program: Program, point: Point, result: Word) -> Iterator[Point]:
    """Invert the relevant declared accesses for this value version only."""
    following = program.reduction_step(point) + 1
    if following < program.reduction_lengths[result.array]:
        yield program.producer(result, following)
        return
    for name, statement in program.statements.items():
        for access in (statement.left, statement.right):
            if access.name == result.array:
                fixed = dict(zip(access.axes, result.indices))
                choices = [(fixed[a],) if a in fixed else range(program.extents[a]) for a in program.axes[name]]
                for indices in product(*choices):
                    yield Point(name, indices)


def dependency_excerpt(program: Program, points: Iterable[Point]) -> DagExcerpt:
    """Return all incident value edges for selected updates, including consumers outside them.

    >>> from deinsum import gemm
    >>> first = Point("C", (0, 0, 0))
    >>> edges = dependency_excerpt(gemm(2, 2, 2), [first]).edges
    >>> Dependency(first, Point("C", (0, 0, 1)), Word("C", (0, 0))) in edges
    True
    """
    selected = frozenset(points)
    edges = set()
    for point in selected:
        words = program.words(point)
        for source, word in zip(program.sources(point), words):
            edges.add(Dependency(source, point, word))
        for consumer in _consumers(program, point, words[-1]):
            edges.add(Dependency(point, consumer, words[-1]))
    return DagExcerpt(selected, frozenset(edges))

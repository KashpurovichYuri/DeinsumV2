"""Inspect symbolic dependence and incident value dependencies without expanding the scalar domain."""

from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from itertools import combinations, product
from typing import NamedTuple

from .model import Access, Point, Program, Word


class AccessEdge(NamedTuple):
    """Identify one dependence edge: ``source`` is read through ``access`` to update ``target``."""

    source: str
    access: Access
    target: str


@dataclass(frozen=True)
class SymbolicGraph:
    """Hold the access-annotated dependence edges of a declaration, with tensors as vertices.

    An accumulator self-edge records that a statement reads the previous
    version of the word it updates.

    >>> from deinsum import fusion, symbolic_graph
    >>> graph = symbolic_graph(fusion(2, 2, 2))
    >>> [(edge.source, edge.target) for edge in graph.edges]
    [('T', 'h'), ('v', 'h'), ('h', 'h'), ('h', 'y'), ('w', 'y'), ('y', 'y')]
    >>> graph.consumers("h")
    ('y',)
    """

    edges: tuple[AccessEdge, ...]

    def consumers(self, tensor: str) -> tuple[str, ...]:
        """List the statements that read a tensor as an operand, in declaration order."""
        return tuple(dict.fromkeys(edge.target for edge in self.edges if edge.source == tensor and edge.target != tensor))


def symbolic_graph(program: Program) -> SymbolicGraph:
    """Collect the dependence edges of a declaration, access by access, from its statements.

    >>> from deinsum import gemm, symbolic_graph
    >>> [(edge.source, edge.target) for edge in symbolic_graph(gemm(2, 2, 2)).edges]
    [('A', 'C'), ('B', 'C'), ('C', 'C')]
    """
    return SymbolicGraph(tuple(AccessEdge(access.name, access, target) for access, target in program.array_edges()))


def candidate_groups(program: Program) -> tuple[tuple[str, ...], ...]:
    """List the statement groups a report counts: each statement alone, then each connected set of them, by size.

    Two statements are joined when the later one reads a tensor the earlier
    one writes. A group of one statement comes first, in declaration order,
    then each larger connected set by size, each in declaration order; a
    statement joined to no other belongs to no group of several. A group is
    what one phase count counts together; it is not a schedule, and the
    whole-program bound is the largest of the groups' counts, never their sum.

    >>> from deinsum import fusion, gemm, mttkrp
    >>> candidate_groups(gemm(2, 2, 2)), candidate_groups(fusion(2, 2, 2)), candidate_groups(mttkrp(2, 2, 2, 2))
    ((('C',),), (('h',), ('y',), ('h', 'y')), (('x',), ('u',), ('x', 'u')))
    """
    names = tuple(program.statements)
    graph = symbolic_graph(program)
    joined = {name: set(graph.consumers(name)) for name in names}  # A statement is named by the tensor it writes.
    for name in names:  # A reader is joined to the statement it reads, whichever was declared first.
        for reader in joined[name]:
            joined[reader].add(name)
    groups = [(name,) for name in names]
    for size in range(2, len(names) + 1):
        for chosen in combinations(names, size):
            reached, pending = {chosen[0]}, [chosen[0]]
            while pending:
                for neighbour in joined[pending.pop()]:
                    if neighbour in chosen and neighbour not in reached:
                        reached.add(neighbour)
                        pending.append(neighbour)
            if len(reached) == size:
                groups.append(chosen)
    return tuple(groups)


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
    if following < program.chain_length(result):
        yield program.producer(result, following)
        return
    for name, statement in program.statements.items():
        for access in statement.operands:
            if access.name != result.array:
                continue
            # A reader fixes the coordinate of each axis it names to the address's coordinate less the access's offset.
            fixed = {axis: index - offset for axis, index, offset in zip(access.axes, result.indices, access.offsets, strict=True)}
            if any(not 0 <= coordinate < program.extents[axis] for axis, coordinate in fixed.items()):
                continue  # The address lies outside what this access selects over the domain.
            choices = [(fixed[a],) if a in fixed else range(program.extents[a]) for a in program.axes[name]]
            for indices in product(*choices):
                if program.in_domain(Point(name, indices)):  # The bounding box of a ruled reader holds points outside its domain.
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


def each_intermediate_feeds_one_consumer(program: Program) -> bool:
    """Test whether every intermediate word feeds at most one consumer update.

    The compulsory-traffic threshold is then the same under every rule
    (research note 4, Theorem 3). A word that several updates read may have
    to stay resident between two reads that no strict trace can bring
    together, so under permission the threshold can drop.

    An access to an intermediate identifies a unique reader only if it fixes
    every consumer axis of extent greater than one. Two operand slots can
    select the same reader: compare their statement and their ordered
    non-singleton axes, since every coordinate on a singleton axis is zero.

    >>> from deinsum import fusion, gemm, mttkrp
    >>> without_a_shared_word = (gemm(2, 2, 2), fusion(2, 3, 5))  # No intermediate; each h read once.
    >>> [each_intermediate_feeds_one_consumer(p) for p in (*without_a_shared_word, mttkrp(2, 3, 4, 5))]
    [True, True, False]
    """
    intermediates = program.intermediates
    readers = {}
    for name, consumer in program.statements.items():
        varying = {axis for axis in program.axes[name] if program.extents[axis] > 1}
        for access in consumer.operands:
            if access.name in intermediates:
                if not varying.issubset(access.axes):
                    return False
                reader = (name, tuple(axis for axis in access.axes if axis in varying))
                if readers.setdefault(access.name, reader) != reader:
                    return False
    return True

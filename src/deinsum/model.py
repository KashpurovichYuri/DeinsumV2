"""Derive SOAP-style domains, ordered addresses and value sources from statements.

Axis names are single letters. Each result is fresh, initialized to zero and
updated once per point, unless ``Program``'s ``in_place`` names its array:
the statement then updates that program input in place, and each address's
first step reads the array's current value. Its free axes and ordered
reduction axes together define a rectangular domain. Statements read external
inputs or *completed elements* of earlier results. Only designated outputs
require a final store.

>>> h = Statement(Access("T", "ijk"), Access("v", "k"), Access("h", "ij"), "k")
>>> y = Statement(Access("h", "ij"), Access("w", "j"), Access("y", "i"), "j")
>>> p = Program({"i": 2, "j": 3, "k": 5}, (h, y), outputs=("y",))
>>> p.axes["y"], p.tensors["T"].shape, p.work, p.compulsory
('ij', (2, 3, 5), 36, 40)
>>> p.sources(Point("y", (1, 2)))
(Point(statement='h', indices=(1, 2, 4)), Word(array='w', indices=(2,)), Point(statement='y', indices=(1, 1)))
"""

from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
from itertools import product
from math import prod
from types import MappingProxyType
from typing import Literal, NamedTuple

_NO_READERS = MappingProxyType({})


@dataclass(frozen=True)
class Word:
    """Identify a logical tensor address in its declared axis order.

    >>> Word("v", (2, 4)).indices
    (2, 4)
    """

    array: str
    indices: tuple[int, ...]


@dataclass(frozen=True)
class Point:
    """Identify an update by its statement's result name and domain coordinates.

    >>> p = Point("C", (1, 2, 4))
    >>> p.statement, p.indices
    ('C', (1, 2, 4))
    """

    statement: str
    indices: tuple[int, ...]


class Move(NamedTuple):
    """Load, store or release (drop) one fast-memory word.

    >>> Move("store", Word("C", (0, 0))).action
    'store'
    """

    action: Literal["load", "store", "drop"]
    word: Word


@dataclass(frozen=True)
class Tensor:
    """Describe the identity and ordered shape of a dense tensor."""

    name: str
    shape: tuple[int, ...]

    @property
    def size(self) -> int:
        """Return the number of scalar addresses."""
        return prod(self.shape)


@dataclass(frozen=True)
class Access:
    """Project a point (or extents) onto a tensor's ordered axes.

    Labels select iteration coordinates for successive tensor dimensions.
    Different accesses to one tensor may use different labels, but must
    agree on its ordered shape (e.g. A[i,k] and A[k,j] in a matrix square).

    >>> Access("T", "jk").coordinates(indices=(1, 2, 4), axes="ijk")
    (2, 4)
    >>> Access("T", "kj").coordinates(indices=(1, 2, 4), axes="ijk")
    (4, 2)
    """

    name: str
    axes: str

    def coordinates(self, indices: tuple[int, ...], axes: str) -> tuple[int, ...]:
        """Select coordinates in the access's declared tensor-axis order."""
        return tuple(indices[axes.index(axis)] for axis in self.axes)


@dataclass(frozen=True)
class Statement:
    """Declare output += left * right, reducing lexicographically on ``reduction``.

    A statement of this form always reads the address it writes. Each
    address of ``output`` starts at the free zero or, when ``Program``'s
    ``in_place`` names the array, at the array's input value, which the
    address's first step then reads: the statement updates the array in
    place, and an earlier statement reading it is a reader of that first
    version, which the statement's updates wait for.

    >>> product = Statement(Access("A", "ik"), Access("B", "kj"), Access("C", "ij"), "k")
    >>> [access.name for access in product.accesses], product.reduction
    (['A', 'B', 'C'], 'k')
    >>> Program({"i": 2, "j": 2, "k": 3}, [product], ("C",)).loop_order("C")  # Free axes outer, the reduction inner.
    'ijk'
    >>> outer = Statement(Access("a", "ij"), Access("b", "ji"), Access("s", ""), "ji")
    >>> Program({"i": 2, "j": 3}, [outer], ("s",)).loop_order("s")  # The reduction's own order, not the extents', is the loop order.
    'ji'
    """

    left: Access
    right: Access
    output: Access
    reduction: str

    @property
    def accesses(self) -> tuple[Access, Access, Access]:
        """Return the left operand, right operand and accumulator accesses."""
        return self.left, self.right, self.output


class Program:
    """Bind statements to positive named extents without enumerating scalar updates.

    ``uses_per_word`` counts prescribed operand slots per address. An update
    reading the same word on the left and right contributes two uses. An array
    no statement writes is a program input; ``in_place`` names the arrays a
    statement writes that the program also starts with, which that statement
    then updates in place, each address's first step reading the array's
    input value. ``updates_in_place`` answers whether a statement does, and
    ``readers_before`` maps the earlier statements reading that value to how
    often each reads one address.

    >>> dot = Statement(Access("a", "k"), Access("b", "k"), Access("c", ""), "k")
    >>> program = Program({"k": 3}, [dot], outputs=("c",))
    >>> program.work, program.compulsory
    (3, 7)
    >>> update = Statement(Access("u", "i"), Access("v", "j"), Access("A", "ij"), "")
    >>> in_place = Program({"i": 2, "j": 2}, [update], ("A",), in_place=("A",))
    >>> in_place.inputs, in_place.compulsory, in_place.sources(Point("A", (0, 1)))
    (('u', 'v', 'A'), 12, (Word(array='u', indices=(0,)), Word(array='v', indices=(1,)), Word(array='A', indices=(0, 1))))
    >>> fresh = Program({"i": 2, "j": 2}, [update], ("A",))
    >>> fresh.inputs, fresh.compulsory, fresh.sources(Point("A", (0, 1)))[-1]
    (('u', 'v'), 8, Word(array='A', indices=(0, 1)))
    """

    def __init__(
        self, extents: Mapping[str, int], statements: Iterable[Statement], outputs: Iterable[str], *, in_place: Iterable[str] = (),
    ):
        self.extents = MappingProxyType(dict(extents))
        if any(not isinstance(axis, str) or len(axis) != 1 or not axis.isalpha() or type(n) is not int or n < 1
               for axis, n in self.extents.items()):
            raise ValueError("expected single-letter axes with positive integral extents")
        statements = tuple(statements)
        writers = {s.output.name: s for s in statements}
        if len(writers) != len(statements) or not statements:
            raise ValueError("each statement must produce a fresh tensor")
        self.statements = MappingProxyType(writers)
        self.outputs = tuple(outputs)
        if not self.outputs or not set(self.outputs) <= writers.keys() or len(set(self.outputs)) != len(self.outputs):
            raise ValueError("expected distinct produced tensors as final outputs")
        updated = tuple(in_place)
        if len(set(updated)) != len(updated):
            raise ValueError(f"in_place names an array twice, not {updated!r}")
        declared = {a.name for s in statements for a in s.accesses}
        if not set(updated) <= declared:
            raise ValueError(f"in_place names {', '.join(repr(name) for name in updated if name not in declared)}, which no access declares")
        if not set(updated) <= writers.keys():
            # Naming an array no statement writes would say nothing: every such array is an input already.
            raise ValueError(f"in_place names {', '.join(repr(name) for name in updated if name not in writers)}, which no statement "
                             "writes; an array no statement writes is an input already")
        self._in_place = frozenset(updated)
        tensors = {}
        domains = {}
        reduction_lengths = {}
        reads: dict[str, dict[str, int]] = defaultdict(dict)  # Per array, the reads each reader prescribes of every address.
        before = {}
        for s in statements:
            name = s.output.name
            axes = s.output.axes + s.reduction
            if len(axes) != len(set(axes)) or not set(axes) <= self.extents.keys():
                raise ValueError(f"invalid free or reduction axes for {name}")
            domains[name] = "".join(axis for axis in self.extents if axis in axes)
            reduction_lengths[name] = prod(self.extents[axis] for axis in s.reduction)
            volume = prod(self.extents[axis] for axis in axes)
            for a in (s.left, s.right):
                # A reader before its producer is a forward read, unless the producer updates an input in
                # place: the reader then reads the array's first version.
                if a.name in writers and a.name not in tensors and not self.updates_in_place(a.name):
                    raise ValueError(f"{name} needs a preceding producer of {a.name}")
            for a in s.accesses:
                if (not isinstance(a.name, str) or not a.name or not isinstance(a.axes, str)
                        or not set(a.axes) <= set(axes) or len(a.axes) != len(set(a.axes))):
                    raise ValueError(f"invalid access {a} in {name}")
                shape = tuple(self.extents[axis] for axis in a.axes)
                if tensors.setdefault(a.name, Tensor(a.name, shape)).shape != shape:
                    raise ValueError(f"access {a.name}[{','.join(a.axes)}] needs shape {shape}, "
                                     f"but {a.name} has shape {tensors[a.name].shape}")
            for a in (s.left, s.right):
                reads[a.name][name] = reads[a.name].get(name, 0) + volume // tensors[a.name].size
            if self.updates_in_place(name):
                # The first step of each address reads the array's first version, an input's, so the reads the
                # earlier statements prescribe of that version are the ones the statement's updates wait for.
                before[name] = MappingProxyType(dict(reads.get(name, {})))
        self.axes = MappingProxyType(domains)
        self.reduction_lengths = MappingProxyType(reduction_lengths)
        self.tensors = MappingProxyType(tensors)
        self.inputs = tuple(name for name in tensors if name not in writers or self.updates_in_place(name))
        self._readers_before = MappingProxyType(before)
        self.uses_per_word = MappingProxyType(Counter({array: sum(readers.values()) for array, readers in reads.items()}))

    @property
    def compulsory(self) -> int:
        """Return required external reads plus final writes in scalar words."""
        return sum(self.tensors[name].size for name in self.inputs + self.outputs)

    @property
    def total_words(self) -> int:
        """Count the words of every tensor: a capacity of at least this admits any legal trace.

        >>> dot = Statement(Access("a", "k"), Access("b", "k"), Access("c", ""), "k")
        >>> Program({"k": 2}, [dot], ("c",)).total_words
        5
        """
        return sum(tensor.size for tensor in self.tensors.values())

    @property
    def intermediates(self) -> tuple[str, ...]:
        """List the produced tensors that are neither final outputs nor inputs, in declaration order.

        An array a statement updates in place is an input, never an
        intermediate: no rule permits it to be made again.

        >>> h = Statement(Access("T", "ijk"), Access("v", "k"), Access("h", "ij"), "k")
        >>> y = Statement(Access("h", "ij"), Access("w", "j"), Access("y", "i"), "j")
        >>> Program({"i": 2, "j": 3, "k": 5}, [h, y], ("y",)).intermediates
        ('h',)
        """
        return tuple(name for name in self.statements if name not in self.outputs and not self.updates_in_place(name))

    @property
    def work(self) -> int:
        """Count all prescribed scalar updates."""
        return sum(self.work_of(name) for name in self.statements)

    def statement(self, name: str) -> Statement:
        """Return the statement that produces a tensor, refusing a name the program does not declare.

        >>> dot = Statement(Access("a", "k"), Access("b", "k"), Access("s", ""), "k")
        >>> Program({"k": 2}, [dot], ("s",)).statement("s") is dot
        True
        >>> Program({"k": 2}, [dot], ("s",)).statement("C")
        Traceback (most recent call last):
            ...
        ValueError: unknown statement 'C'; the program declares ('s',)
        """
        if name not in self.statements:
            raise ValueError(f"unknown statement {name!r}; the program declares {tuple(self.statements)}")
        return self.statements[name]

    def work_of(self, name: str) -> int:
        """Count the prescribed scalar updates of one statement.

        >>> dot = Statement(Access("a", "k"), Access("b", "k"), Access("s", ""), "k")
        >>> program = Program({"k": 3}, [dot], ("s",))
        >>> program.work_of("s"), program.work
        (3, 3)
        >>> program.work_of("v")
        Traceback (most recent call last):
            ...
        ValueError: unknown statement 'v'; the program declares ('s',)
        """
        self.statement(name)
        return prod(self.extents[axis] for axis in self.axes[name])

    def same_as(self, other: "Program") -> bool:
        """Compare two declarations by extents, statement order, outputs and the arrays updated in place, ignoring extent insertion order.

        >>> dot = Statement(Access("a", "k"), Access("b", "k"), Access("s", ""), "k")
        >>> Program({"k": 2}, [dot], ("s",)).same_as(Program({"k": 2}, [dot], ("s",)))
        True
        >>> Program({"k": 2}, [dot], ("s",)).same_as(Program({"k": 3}, [dot], ("s",)))
        False
        >>> update = Statement(Access("u", "i"), Access("v", "j"), Access("A", "ij"), "")
        >>> fresh = Program({"i": 2, "j": 2}, [update], ("A",))
        >>> fresh.same_as(Program(fresh.extents, [update], ("A",), in_place=("A",)))  # A fresh product is no update in place.
        False
        """
        return (dict(self.extents) == dict(other.extents)
                and list(self.statements.values()) == list(other.statements.values())
                and self.outputs == other.outputs
                and tuple(name for name in self.statements if self.updates_in_place(name))
                == tuple(name for name in other.statements if other.updates_in_place(name)))

    def point(self, name: str, **coordinates: int) -> Point:
        """Address an update by named indices, independent of domain axis order.

        >>> dot = Statement(Access("a", "k"), Access("b", "k"), Access("s", ""), "k")
        >>> p = Program({"k": 3}, [dot], ("s",))
        >>> p.point("s", k=1)
        Point(statement='s', indices=(1,))
        >>> p.point("s", j=1)
        Traceback (most recent call last):
        ...
        ValueError: expected coordinates k for s
        """
        axes = self.axes[name]
        if coordinates.keys() != set(axes):
            raise ValueError(f"expected coordinates {axes} for {name}")
        return Point(name, tuple(coordinates[a] for a in axes))

    def loop_order(self, name: str) -> str:
        """Return a loop order over the domain axes that keeps each reduction in its declared order.

        Free axes keep their domain positions; only the reduction axes are rearranged.

        >>> s = Statement(Access("a", "ij"), Access("b", "ji"), Access("s", ""), "ji")
        >>> Program({"i": 2, "j": 3}, [s], ("s",)).loop_order("s")
        'ji'
        """
        statement = self.statements[name]
        reduction = iter(statement.reduction)
        return "".join(next(reduction) if a in statement.reduction else a for a in self.axes[name])

    def points(self, name: str, *, traversal: str | None = None) -> Iterator[Point]:
        """Visit a statement's updates in a loop order, addressing each in domain axis order.

        The default is ``loop_order(name)``. An explicit ``traversal`` may break the
        declared reduction order; replay rejects the resulting trace.

        >>> s = Statement(Access("a", "ij"), Access("b", "ji"), Access("s", ""), "ji")
        >>> p = Program({"i": 2, "j": 3}, [s], ("s",))
        >>> [p.reduction_step(q) for q in p.points("s")]
        [0, 1, 2, 3, 4, 5]
        >>> [q.indices for q in p.points("s", traversal="ij")]
        [(0, 0), (0, 1), (0, 2), (1, 0), (1, 1), (1, 2)]
        """
        axes = self.axes[name]
        order = self.loop_order(name) if traversal is None else traversal
        if sorted(order) != sorted(axes):
            raise ValueError(f"expected a permutation of {axes}")
        positions = [order.index(a) for a in axes]
        for indices in product(*(range(self.extents[a]) for a in order)):
            yield Point(name, tuple(indices[pos] for pos in positions))

    def words(self, point: Point) -> tuple[Word, ...]:
        """Return the two operand addresses and distinct accumulator at a legal point."""
        axes = self.axes.get(point.statement)
        if (axes is None or len(point.indices) != len(axes)
                or any(type(i) is not int or not 0 <= i < self.extents[a] for a, i in zip(axes, point.indices))):
            raise ValueError(f"out-of-domain update: {point}")
        return tuple(Word(a.name, a.coordinates(point.indices, axes))
                     for a in self.statements[point.statement].accesses)

    def producer(self, word: Word, step: int = -1) -> Point:
        """Identify the producer of a word's value at a zero-based reduction step.

        ``step=-1`` names the completed value that later statements may read.

        >>> h = Statement(Access("T", "ijk"), Access("v", "k"), Access("h", "ij"), "k")
        >>> p = Program({"i": 2, "j": 3, "k": 5}, [h], ("h",))
        >>> p.producer(Word("h", (1, 2)))
        Point(statement='h', indices=(1, 2, 4))
        >>> p.producer(Word("h", (1, 2)), step=0)
        Point(statement='h', indices=(1, 2, 0))
        >>> p.producer(Word("v", (2,)))
        Traceback (most recent call last):
        ...
        ValueError: no producer for Word(array='v', indices=(2,))
        """
        if word.array not in self.statements:
            raise ValueError(f"no producer for {word}")
        self.validate_word(word)
        s = self.statements[word.array]
        coords = dict(zip(s.output.axes, word.indices, strict=True))
        size = self.reduction_lengths[word.array]
        if step == -1:
            step = size - 1
        if not 0 <= step < size:
            raise ValueError("reduction step outside domain")
        for a in reversed(s.reduction):
            step, coords[a] = divmod(step, self.extents[a])
        return Point(word.array, tuple(coords[a] for a in self.axes[word.array]))

    def reduction_step(self, point: Point) -> int:
        """Return the zero-based position of an update in its accumulator's ordered chain.

        >>> s = Statement(Access("a", "ij"), Access("b", "ji"), Access("s", ""), "ji")
        >>> Program({"i": 2, "j": 3}, [s], ("s",)).reduction_step(Point("s", (0, 2)))
        4
        """
        step = 0
        for a in self.statements[point.statement].reduction:
            step = step * self.extents[a] + point.indices[self.axes[point.statement].index(a)]
        return step

    def validate_word(self, word: Word) -> None:
        """Reject unknown tensors, noninteger coordinates and out-of-range addresses."""
        tensor = self.tensors.get(word.array)
        if (tensor is None or not isinstance(word.indices, tuple) or len(word.indices) != len(tensor.shape)
                or any(type(i) is not int or not 0 <= i < n for i, n in zip(word.indices, tensor.shape))):
            raise ValueError(f"out-of-range word: {word}")

    def updates_in_place(self, name: str) -> bool:
        """Tell whether the statement writing an array updates it in place, each address's first step reading the array's input value.

        ``in_place`` names such arrays. The array is then a program input
        whatever statement writes it, and never an intermediate.

        >>> update = Statement(Access("u", "i"), Access("v", "j"), Access("A", "ij"), "")
        >>> Program({"i": 2, "j": 2}, [update], ("A",), in_place=("A",)).updates_in_place("A")
        True
        >>> Program({"i": 2, "j": 2}, [update], ("A",)).updates_in_place("A")
        False
        >>> Program({"i": 2, "j": 2}, [update], ("A",), in_place=("A",)).updates_in_place("u")
        Traceback (most recent call last):
            ...
        ValueError: unknown statement 'u'; the program declares ('A',)
        """
        self.statement(name)
        return name in self._in_place

    def sources(self, point: Point) -> tuple[Word | Point, ...]:
        """Return the value each access of an update reads: the operands in order, then the accumulator's.

        A read of a produced tensor names the update whose value it sees, the
        completed one or the previous step of its own chain; a read of an
        input names its word. At the first step of a fresh result that word is
        the free zero, and at the first step of a statement that updates its
        array in place it is the input the statement updates.

        >>> update = Statement(Access("u", "i"), Access("v", "j"), Access("A", "ij"), "")
        >>> Program({"i": 2, "j": 2}, [update], ("A",), in_place=("A",)).sources(Point("A", (1, 0)))
        (Word(array='u', indices=(1,)), Word(array='v', indices=(0,)), Word(array='A', indices=(1, 0)))
        """
        left, right, dest = self.words(point)
        step = self.reduction_step(point)
        operands = tuple(self._read_source(word, point.statement) for word in (left, right))
        return (*operands, self.producer(dest, step - 1) if step else dest)

    def _read_source(self, word: Word, reader: str) -> Word | Point:
        """Name the value a read sees: an input's word, or the update that completed a produced tensor's element.

        A statement declared before a statement updating an array in place
        reads the array's first version, the input, since the in-place updates
        come later in canonical order.
        """
        if word.array not in self.statements or reader in self.readers_before(word.array):
            return word
        return self.producer(word)

    def readers_before(self, name: str) -> Mapping[str, int]:
        """Map each earlier statement reading the addresses a statement updates in place to how many times it reads one address.

        An update of the statement overwrites that first version, so it
        waits for these reads. A statement whose result is fresh has no such
        reader, and the mapping is empty.

        >>> reader = Statement(Access("A", "ij"), Access("w", "j"), Access("y", "i"), "j")
        >>> update = Statement(Access("u", "i"), Access("v", "j"), Access("A", "ij"), "")
        >>> p = Program({"i": 2, "j": 2}, [reader, update], ("y", "A"), in_place=("A",))
        >>> p.readers_before("A"), dict(p.readers_before("y"))
        (mappingproxy({'y': 1}), {})
        >>> p.readers_before("w")
        Traceback (most recent call last):
            ...
        ValueError: unknown statement 'w'; the program declares ('y', 'A')
        """
        self.statement(name)
        return self._readers_before.get(name, _NO_READERS)

    def array_edges(self) -> Iterator[tuple[Access, str]]:
        """Yield access-annotated SDG edges, including accumulator self-edges."""
        for name, statement in self.statements.items():
            for access in statement.accesses:
                yield access, name

    def incidence(self, name: str) -> tuple[tuple[int, ...], ...]:
        """Return which domain axes each access of a statement depends on: one row per access, one column per axis.

        >>> from deinsum import gemm
        >>> gemm(2, 2, 2).incidence("C")
        ((1, 0, 1), (0, 1, 1), (1, 1, 0))
        >>> gemm(2, 2, 2).incidence("A")
        Traceback (most recent call last):
            ...
        ValueError: unknown statement 'A'; the program declares ('C',)
        """
        self.statement(name)
        return tuple(tuple(int(axis in access.axes) for axis in self.axes[name]) for access in self.statements[name].accesses)

    def free_axes(self, name: str) -> str:
        """Return the axes a statement's output is indexed by, in declared order, apart from its reduction axes.

        >>> from deinsum import gemm, mttkrp
        >>> [mttkrp(2, 2, 2, 2).free_axes(member) for member in ("x", "u")], gemm(2, 2, 2).free_axes("C")
        (['jkl', 'il'], 'ij')
        """
        self.statement(name)
        return "".join(axis for axis in self.axes[name] if axis not in self.statements[name].reduction)

    def address_groups(self, points: Iterable[Point]) -> dict[Word, set[Point]]:
        """Group selected points by shared address; keys give the access image."""
        groups = defaultdict(set)
        for point in points:
            for word in self.words(point):
                groups[word].add(point)
        return dict(groups)

    def update_with_most_words(self, name: str) -> tuple[Point, tuple[Word, ...]]:
        """Find an update of one statement needing as many distinct words as any of its updates.

        Only the two operands can select one word, since an operand never
        shares its statement's output name. They differ wherever the two
        labels of one tensor dimension name different axes that are not both
        of extent one; the first such dimension gives the witness, so the
        domain is never visited.

        >>> square = Statement(Access("A", "ik"), Access("A", "kj"), Access("C", "ij"), "k")
        >>> point, words = Program(dict(i=2, j=2, k=2), [square], ("C",)).update_with_most_words("C")
        >>> point
        Point(statement='C', indices=(0, 0, 1))
        >>> words
        (Word(array='A', indices=(0, 1)), Word(array='A', indices=(1, 0)), Word(array='C', indices=(0, 0)))
        """
        if name not in self.statements:
            raise ValueError(f"unknown statement {name!r}")
        left, right, _ = self.statements[name].accesses
        coordinates = dict.fromkeys(self.axes[name], 0)
        for x, y in zip(left.axes, right.axes):
            if left.name == right.name and x != y and (self.extents[x] > 1 or self.extents[y] > 1):
                coordinates[x if self.extents[y] == 1 else y] = 1
                break
        point = Point(name, tuple(coordinates[axis] for axis in self.axes[name]))
        return point, tuple(dict.fromkeys(self.words(point)))

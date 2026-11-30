"""Describe classical GEMM independently of a schedule or matrix values.

An update has three iteration coordinates, but each of its operands has a
two-coordinate address. For instance, changing only ``j`` preserves the left
input word without introducing a dependency between the two updates.

>>> Update(0, 0, 0).words()[0] == Update(0, 1, 0).words()[0]
True
"""

from collections.abc import Iterator
from dataclasses import dataclass
from itertools import product
from math import prod
from typing import Literal, NamedTuple


class Word(NamedTuple):
    """Matrix address used by GEMM traces; residence and value belong to replay."""

    array: str
    row: int
    col: int


class Update(NamedTuple):
    """Multiply–accumulate at (i, j, k), consuming the current C[i,j] version."""

    i: int
    j: int
    k: int

    def words(self) -> tuple[Word, Word, Word]:
        """Return addresses for standard GEMM. For other maps use statement.words."""
        return STANDARD_GEMM.words(self)


@dataclass(frozen=True)
class Tensor:
    """A named dense tensor with an ordered shape, independent of its values."""

    name: str
    shape: tuple[int, ...]

    @property
    def size(self) -> int:
        """Number of distinct words in the full tensor."""
        return prod(self.shape)


@dataclass(frozen=True)
class Access:
    """Coordinate projection onto a named tensor, in declared axis order.

    Apply the same projection to an iteration point to find its address or
    to rectangular domain extents to infer its shape. E.g. a supplied
    transposed right operand uses ``Access("T", "jk")``.

    >>> Access("T", "jk").coordinates(Update(1, 2, 4))
    (2, 4)
    """

    name: str
    axes: str

    def coordinates(self, ijk: tuple[int, int, int]) -> tuple[int, ...]:
        """Project coordinates (or extents) in i,j,k order onto the tensor axes."""
        return tuple(ijk["ijk".index(axis)] for axis in self.axes)

    def word(self, point: Update) -> Word:
        """Apply a GEMM matrix access to a point and label the resulting word."""
        row, col = self.coordinates(point)
        return Word(self.name, row, col)


@dataclass(frozen=True)
class GemmStatement:
    """Accesses for one multiply–accumulate, ordered in k for each (i,j).

    Each matrix may be renamed or have its two axes permuted. Repeated axes
    and aliased tensors would change the GEMM graph and its I/O bound.
    """

    left: Access = Access("A", "ik")
    right: Access = Access("B", "kj")
    output: Access = Access("C", "ij")

    def __post_init__(self) -> None:
        accesses = (self.left, self.right, self.output)
        if any(not access.name for access in accesses) or len({a.name for a in accesses}) != 3:
            raise ValueError("GEMM requires three distinct nonempty tensor names")
        for access, axes in zip(accesses, ("ik", "kj", "ij")):
            if sorted(access.axes) != sorted(axes):
                raise ValueError(f"{access.name} must project the axes {axes}")

    def words(self, point: Update) -> tuple[Word, Word, Word]:
        """Address the two operands and accumulator, in arithmetic role order."""
        return self.left.word(point), self.right.word(point), self.output.word(point)


STANDARD_GEMM = GemmStatement()


class Move(NamedTuple):
    """Load or store one word, or release its fast copy (``drop``) for free."""

    action: Literal["load", "store", "drop"]
    word: Word


@dataclass(frozen=True)
class Gemm:
    """Bind a GEMM statement to a positive rectangular iteration domain.

    >>> p = Gemm(2, 3, 5, GemmStatement(right=Access("T", "jk")))
    >>> p.tensors
    (Tensor(name='A', shape=(2, 5)), Tensor(name='T', shape=(3, 5)), Tensor(name='C', shape=(2, 3)))
    """

    rows: int
    cols: int
    depth: int
    statement: GemmStatement = STANDARD_GEMM

    def __post_init__(self) -> None:
        if min(self.rows, self.cols, self.depth) < 1:
            raise ValueError("GEMM extents must be positive")

    def outputs(self) -> Iterator[tuple[int, int]]:
        """Iterate over output coordinates, one per ordered reduction chain."""
        return product(range(self.rows), range(self.cols))

    @property
    def tensors(self) -> tuple[Tensor, ...]:
        """Full-domain projections in operand order, without enumerating points."""
        extents = self.rows, self.cols, self.depth
        accesses = self.statement.left, self.statement.right, self.statement.output
        return tuple(Tensor(access.name, access.coordinates(extents)) for access in accesses)

    def points(self) -> Iterator[Update]:
        """Yield scalar updates in lexicographic (i,j,k) order for finite examples."""
        for i, j in self.outputs():
            for k in range(self.depth):
                yield Update(i, j, k)

    def contains(self, point: Update) -> bool:
        """Test the three index bounds, independently of execution order."""
        return 0 <= point.i < self.rows and 0 <= point.j < self.cols and 0 <= point.k < self.depth

"""Describe classical GEMM independently of a schedule or matrix values.

An update has three iteration coordinates, but each of its operands has a
two-coordinate address. For instance, changing only ``j`` preserves the left
input word without introducing a dependency between the two updates.

>>> Update(0, 0, 0).words()[0] == Update(0, 1, 0).words()[0]
True
"""

from dataclasses import dataclass
from collections.abc import Iterator
from itertools import product
from typing import Literal, NamedTuple


class Word(NamedTuple):
    """Logical address of one scalar; residence and value are recorded by replay."""

    array: Literal["A", "B", "C"]
    row: int
    col: int


class Update(NamedTuple):
    """Multiply–accumulate at (i, j, k), consuming the current C[i,j] version."""

    i: int
    j: int
    k: int

    def words(self) -> tuple[Word, Word, Word]:
        """Return the left input, right input and in-place accumulator, in that order."""
        return Word("A", self.i, self.k), Word("B", self.k, self.j), Word("C", self.i, self.j)


class Move(NamedTuple):
    """Load or store one word, or release its fast copy (``drop``) for free."""

    action: Literal["load", "store", "drop"]
    word: Word


@dataclass(frozen=True)
class Gemm:
    """Domain of C = AB: shapes are (rows, depth), (depth, cols), (rows, cols)."""

    rows: int
    cols: int
    depth: int

    def __post_init__(self) -> None:
        if min(self.rows, self.cols, self.depth) < 1:
            raise ValueError("GEMM extents must be positive")

    def outputs(self) -> Iterator[tuple[int, int]]:
        """Iterate over output coordinates, one per ordered reduction chain."""
        return product(range(self.rows), range(self.cols))

    def contains(self, point: Update) -> bool:
        """Test the three index bounds, independently of execution order."""
        return 0 <= point.i < self.rows and 0 <= point.j < self.cols and 0 <= point.k < self.depth

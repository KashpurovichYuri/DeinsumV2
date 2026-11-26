"""GEMM iteration points, logical words, and schedule instructions."""

from dataclasses import dataclass
from collections.abc import Iterator
from itertools import product
from typing import Literal, NamedTuple


class Word(NamedTuple):
    array: Literal["A", "B", "C"]
    row: int
    col: int


class Update(NamedTuple):
    i: int
    j: int
    k: int

    def words(self) -> tuple[Word, Word, Word]:
        return Word("A", self.i, self.k), Word("B", self.k, self.j), Word("C", self.i, self.j)


class Move(NamedTuple):
    action: Literal["load", "store", "drop"]
    word: Word


@dataclass(frozen=True)
class Gemm:
    rows: int
    cols: int
    depth: int

    def __post_init__(self) -> None:
        if min(self.rows, self.cols, self.depth) < 1:
            raise ValueError("GEMM extents must be positive")

    def outputs(self) -> Iterator[tuple[int, int]]:
        return product(range(self.rows), range(self.cols))

    def contains(self, point: Update) -> bool:
        return 0 <= point.i < self.rows and 0 <= point.j < self.cols and 0 <= point.k < self.depth

"""The fixed two-statement example and the two hand schedules in research note 2."""

from collections.abc import Iterator

from .model import Access, Move, Point, Program, Statement, Word
from .schedules import ordered_trace


def two_stage(i: int, j: int, k: int) -> Program:
    """Declare h[i,j] reduced in k, then y[i] reduced in j using completed h.

    >>> p = two_stage(2, 3, 5)
    >>> p.inputs, p.outputs, p.axes["h"], p.axes["y"]
    (('T', 'v', 'w'), ('y',), 'ijk', 'ij')
    """
    return Program(dict(i=i, j=j, k=k), (
        Statement(Access("T", "ijk"), Access("v", "k"), Access("h", "ij"), "k"),
        Statement(Access("h", "ij"), Access("w", "j"), Access("y", "i"), "j"),
    ), outputs=("y",))


def materialized(program: Program) -> Iterator[Move | Point]:
    """Compute and release all of h before loading it for y."""
    return ordered_trace(program, [program.points("h"), program.points("y")])


def fused(program: Program) -> Iterator[Move | Point]:
    """Preload both vectors; finish and immediately consume each h in i,j order."""
    order = []
    for point in program.points("y"):
        i, j = point.indices
        order.extend(Point("h", (i, j, k)) for k in range(program.extents["k"]))
        order.append(point)
    vectors = (Word(name, (n,)) for name in ("v", "w") for n in range(program.tensors[name].size))
    return ordered_trace(program, [order], preload=vectors)


# The order printed in research note 2. It can be replayed without the search.
TINY_WITNESS = (
    Point("h", (0, 0, 0)), Point("h", (0, 0, 1)),
    Point("h", (0, 1, 0)), Point("h", (0, 1, 1)),
    Point("y", (0, 0)), Point("y", (0, 1)),
    Point("h", (1, 0, 0)), Point("h", (1, 0, 1)), Point("y", (1, 0)),
    Point("h", (1, 1, 0)), Point("h", (1, 1, 1)), Point("y", (1, 1)),
)


if __name__ == "__main__":
    from .exact import search_threshold
    from .replay import replay

    p = two_stage(2, 2, 2)
    inputs = {"T": [[[1, 2], [3, 4]], [[5, 6], [7, 8]]], "v": [2, -1], "w": [3, -2]}
    print("Materialized:", replay(p, inputs, 4, materialized(p)))
    print("Preloaded vectors:", replay(p, inputs, 7, fused(p)))
    result = search_threshold(p)
    print(f"{result.legal_orders} legal orders; threshold {result.capacity} words")
    print("Retained witness:", replay(p, inputs, 6, ordered_trace(p, [TINY_WITNESS])))

"""Sequential MTTKRP on the fixed binary path in Deinsum §IV-E, Fig. 4.

Run ``python3 -m contractions.mttkrp`` to compare hand schedules, select a
rank-slab width by replay, and check the tiny compulsory-traffic threshold.
"""

from collections.abc import Iterator
from itertools import chain

from .model import Access, Move, Point, Program, Statement
from .schedules import ordered_trace


def mttkrp(i: int, j: int, k: int, l: int) -> Program:
    """Produce x[j,k,l] once; reduce t[i,j,k]*x[j,k,l] into u[i,l] in (j,k) order.

    The rank axis l is shared by the factors. An empty reduction means a
    single update of a fresh zero, with the distinct result slot resident.

    >>> p = mttkrp(2, 3, 4, 5)
    >>> p.axes["x"], p.axes["u"], p.work, p.compulsory
    ('jkl', 'ijkl', 180, 69)
    >>> p.sources(Point("u", (1, 2, 0, 4)))
    (Word(array='t', indices=(1, 2, 0)), Point(statement='x', indices=(2, 0, 4)), Point(statement='u', indices=(1, 1, 3, 4)))
    """
    return Program(dict(i=i, j=j, k=k, l=l), (
        Statement(Access("v", "jl"), Access("w", "kl"), Access("x", "jkl"), ""),
        Statement(Access("t", "ijk"), Access("x", "jkl"), Access("u", "il"), "jk"),
    ), outputs=("u",))


def producer_first(program: Program, *, materialize: bool) -> Iterator[Move | Point]:
    """Produce all of x, then compute u. If materialize, store and release x between them.

    Without the split, each x stays resident until consumed by the last row.
    At all extents two, this one-group order is the note's retained witness.
    """
    producer, consumer = program.points("x"), program.points("u")
    groups = (producer, consumer) if materialize else (chain(producer, consumer),)
    return ordered_trace(program, groups)


def rank_slabs(program: Program, width: int) -> Iterator[Move | Point]:
    """Within a slab of rank columns, produce each x and immediately use it for all i.

    Clip the last slab. A split releases t, which must be read again in the
    next slab; v, w and u have disjoint addresses in distinct slabs. Widths
    from 1 through the rank extent enumerate the whole candidate family.
    """
    rank = program.extents["l"]
    if type(width) is not int or not 1 <= width <= rank:
        raise ValueError("width must be between one and the rank extent")

    def slab(start):
        for j in range(program.extents["j"]):
            for k in range(program.extents["k"]):
                for l in range(start, min(start + width, rank)):
                    yield Point("x", (j, k, l))
                    for i in range(program.extents["i"]):
                        yield Point("u", (i, j, k, l))

    return ordered_trace(program, (slab(start) for start in range(0, rank, width)))


if __name__ == "__main__":
    from .exact import search_threshold
    from .replay import replay
    from .schedules import choose_parameter

    p = mttkrp(2, 2, 2, 2)
    data = {"t": [[[1, 2], [3, 4]], [[-1, 0], [2, 5]]],
            "v": [[2, -1], [3, 4]], "w": [[-2, 1], [5, 2]]}
    print(f"{p.work} updates; compulsory traffic {p.compulsory} words")
    print("Store x:", replay(p, data, 10, producer_first(p, materialize=True)))
    print("Retain x:", replay(p, data, 11, producer_first(p, materialize=False)))
    for capacity in (10, 11, 12):
        widths = ((b, rank_slabs(p, b)) for b in range(1, p.extents["l"] + 1))
        print(f"Best rank slab at S={capacity}:", choose_parameter(p, data, capacity, widths))
    tiny = search_threshold(p)
    print(f"{tiny.legal_orders:,} legal orders; exact threshold {tiny.capacity}")
    print("Search witness:", replay(p, data, tiny.capacity, ordered_trace(p, [tiny.order])))

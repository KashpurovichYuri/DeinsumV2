"""Sequential MTTKRP on the fixed binary path in Deinsum §IV-E, Fig. 4.

Run ``python3 -m deinsum mttkrp`` to compare hand schedules, select a
rank-slab width by replay, and check the tiny compulsory-traffic threshold.
"""

from collections.abc import Iterator
from itertools import product

from ..model import Access, Move, Point, Program, Statement, Word
from ..schedules import emit_moves_for_grouped_updates, schedule_in_statement_order


def mttkrp(i: int, j: int, k: int, l: int) -> Program:
    """Declare x[j,k,l] = v[j,l] w[k,l], then u[i,l] reduced in (j,k) order by t[i,j,k] x[j,k,l].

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


def _check_mttkrp(program: Program) -> None:
    """Check that the program is the fixed MTTKRP path this schedule was written for."""
    if not set("ijkl") <= program.extents.keys() or not program.same_as(mttkrp(*(program.extents[a] for a in "ijkl"))):
        raise ValueError("expected the fixed path: x[j,k,l] = v[j,l] w[k,l], then u[i,l] = sum_{j,k} t[i,j,k] x[j,k,l]")


def reuse_each_x_across_rows(program: Program, rank_block_width: int) -> Iterator[Move | Point]:
    """Emit a rank-block order that makes each x and immediately uses it for every row.

    The program must be the declaration that ``mttkrp`` builds.

    Clip the last slab. A split releases t, which must be read again in the
    next slab; v, w and u have disjoint addresses in distinct slabs. Widths
    from 1 through the rank extent enumerate the whole candidate family.

    >>> p = mttkrp(2, 2, 2, 2)
    >>> trace = reuse_each_x_across_rows(p, rank_block_width=1)
    >>> sum(isinstance(op, Point) for op in trace) == p.work
    True
    """
    _check_mttkrp(program)
    rank = program.extents["l"]
    width = rank_block_width
    if type(width) is not int or not 1 <= width <= rank:
        raise ValueError("width must be between one and the rank extent")

    def slab(start):
        """Visit reductions in order inside this block of columns."""
        for j in range(program.extents["j"]):
            for k in range(program.extents["k"]):
                for l in range(start, min(start + width, rank)):
                    yield program.point("x", j=j, k=k, l=l)
                    for i in range(program.extents["i"]):
                        yield program.point("u", i=i, j=j, k=k, l=l)

    return emit_moves_for_grouped_updates(program, (slab(start) for start in range(0, rank, width)))


def one_extra_read_witness(program: Program) -> Iterator[Move | Point]:
    """Emit the note's tiny order with one extra load of w[1,0]; it fits ten words.

    >>> p = mttkrp(2, 2, 2, 2)
    >>> trace = one_extra_read_witness(p)
    >>> sum(op == Move("load", Word("w", (1, 0))) for op in trace)
    2
    """
    _check_mttkrp(program)
    if any(program.extents[a] != 2 for a in "ijkl"):
        raise ValueError("the retained witness requires all extents two")
    order = []
    for j, k in product(range(2), repeat=2):
        order.extend(program.point("x", j=j, k=k, l=l) for l in range(2))
        order.extend(program.point("u", i=i, j=j, k=k, l=l) for i, l in product(range(2), repeat=2))
    factor = Word("w", (1, 0))
    first = program.point("x", j=0, k=1, l=0)
    last = program.point("x", j=1, k=1, l=0)
    for op in emit_moves_for_grouped_updates(program, [order]):
        if op == last:
            yield Move("load", factor)
        yield op
        if op == first:
            yield Move("drop", factor)


def demonstrate() -> None:
    """Print feasible costs, small exact witnesses and the joint phase bound."""
    from ..bounds import three_projection_bound
    from ..exact import min_capacity_at_compulsory_traffic
    from ..replay import replay
    from ..schedules import best_feasible_candidate_by_replay

    p = mttkrp(2, 2, 2, 2)
    data = {"t": [[[1, 2], [3, 4]], [[-1, 0], [2, 5]]],
            "v": [[2, -1], [3, 4]], "w": [[-2, 1], [5, 2]]}
    print(f"{p.work} updates; compulsory traffic {p.compulsory} words")
    print("Store x:", replay(p, data, 10, schedule_in_statement_order(p, release_between_statements=True)))
    print("Retain x:", replay(p, data, 11, schedule_in_statement_order(p)))
    print("One extra read:", replay(p, data, 10, one_extra_read_witness(p)))
    for capacity in (10, 11, 12):
        widths = ((b, reuse_each_x_across_rows(p, b)) for b in range(1, p.extents["l"] + 1))
        print(f"Best rank slab at S={capacity}:", best_feasible_candidate_by_replay(p, data, capacity, widths))
    tiny = min_capacity_at_compulsory_traffic(p)
    print(f"{tiny.legal_orders:,} legal orders; exact threshold {tiny.capacity}")
    print("Search witness:", replay(p, data, tiny.capacity, emit_moves_for_grouped_updates(p, [tiny.order])))
    large = mttkrp(8, 8, 8, 8)
    for budget in (20, 24):
        print(f"Joint phase lower bound (all extents 8, S=8, X={budget}):",
              three_projection_bound(large, "u", 8, budget=budget))

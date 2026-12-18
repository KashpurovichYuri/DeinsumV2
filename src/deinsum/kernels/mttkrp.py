"""Sequential MTTKRP on the fixed binary path in Deinsum §IV-E, Fig. 4.

Run ``python -m deinsum mttkrp`` to compare hand schedules under both rules,
select a rank-slab width by replay, and check the tiny compulsory-traffic
threshold.
"""

from collections.abc import Iterable, Iterator, Mapping
from itertools import chain, product

from ..model import Access, Move, Point, Program, Statement, Word
from ..replay import Replay
from ..schedules import box_updates, emit_moves_for_grouped_updates, schedule_in_statement_order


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


def _check_box(rows: int, columns: int) -> None:
    """Check that a box is given by two positive side lengths."""
    if any(type(side) is not int or side < 1 for side in (rows, columns)):
        raise ValueError("box sides must be positive integers")


def _output_boxes(program: Program, rows: int, columns: int) -> Iterable[tuple[range, range]]:
    """Yield the clipped row and column ranges of each output box."""
    for i0 in range(0, program.extents["i"], rows):
        for l0 in range(0, program.extents["l"], columns):
            yield range(i0, min(i0 + rows, program.extents["i"])), range(l0, min(l0 + columns, program.extents["l"]))


def _recompute_group(program: Program, rows: range, columns: range) -> Iterator[Point]:
    """Yield one box's order: at each step and column, the product and then the updates of the box's rows."""
    for j, k in product(range(program.extents["j"]), range(program.extents["k"])):
        for l in columns:
            yield program.point("x", j=j, k=k, l=l)
            for i in rows:
                yield program.point("u", i=i, j=j, k=k, l=l)


def recompute_x_in_box(
    program: Program, rows: int, columns: int, *, hold: Mapping[str, str] | None = None,
) -> Iterator[Move | Point]:
    """Make each product again inside the box of outputs that consumes it.

    The program must be the declaration that ``mttkrp`` builds. One box covers
    ``rows`` of i and ``columns`` of l, clipped at the edges, and is one group
    of ``emit_moves_for_grouped_updates``: at each (j,k) step and each column
    of the box, x[j,k,l] is made and then that column's rows are updated. No x
    is stored and each is made once per row block, so a box narrower than i
    repeats work and is accepted by the default rule or one permitting x; a
    box of all rows repeats nothing and every rule accepts it.

    ``hold`` is the emitter's. ``{"w": "jk"}`` keeps the box's outputs
    resident and reads v once per j and t, w once per step, which needs at
    most ``rows*columns + rows + columns + 2`` words. The default keeps every
    w of a box from its first to its last j: it reads less where that fits.

    >>> from deinsum import replay
    >>> p = mttkrp(2, 2, 2, 2)
    >>> data = {"t": [[[1, 2], [3, 4]], [[-1, 0], [2, 5]]], "v": [[2, -1], [3, 4]], "w": [[-2, 1], [5, 2]]}
    >>> replay(p, data, 6, recompute_x_in_box(p, 2, 1))
    Replay(outputs={'u': [[58, 39], [67, 49]]}, reads=24, writes=4, peak=6, updates=24)
    >>> replay(p, data, 5, recompute_x_in_box(p, 2, 1, hold={"w": "jk"}))
    Replay(outputs={'u': [[58, 39], [67, 49]]}, reads=28, writes=4, peak=5, updates=24)
    """
    _check_mttkrp(program)
    _check_box(rows, columns)
    boxes = list(_output_boxes(program, rows, columns))
    return emit_moves_for_grouped_updates(program, (_recompute_group(program, r, c) for r, c in boxes), hold=hold)


def store_x_then_tile_u(program: Program, rows: int, columns: int) -> Iterator[Move | Point]:
    """Store every x where it is made, then tile the consumer over output boxes.

    The program must be the declaration that ``mttkrp`` builds. One group per
    (k,l) pair makes x[j,k,l] for all j in three words and stores it; each
    output box of ``rows`` by ``columns``, clipped at the edges, is then one
    group of ``emit_moves_for_grouped_updates``, which loads the stored
    products. No point repeats, so either recomputation rule accepts the trace.

    >>> p = mttkrp(2, 2, 2, 2)
    >>> trace = list(store_x_then_tile_u(p, 2, 2))
    >>> sum(op == Move("store", Word("x", (0, 0, 0))) for op in trace), sum(isinstance(op, Point) for op in trace)
    (1, 24)
    """
    _check_mttkrp(program)
    _check_box(rows, columns)
    J, K, L = (program.extents[a] for a in "jkl")
    pairs = ([program.point("x", j=j, k=k, l=l) for j in range(J)] for k, l in product(range(K), range(L)))
    tiles = (box_updates(program, "u", {"i": r, "l": c}) for r, c in _output_boxes(program, rows, columns))
    return emit_moves_for_grouped_updates(program, chain(pairs, tiles))


# Largest side of the output boxes the candidate family tries, in either axis.
BOX_SIDE = 4


def candidate_schedules(program: Program) -> list[tuple[tuple[str, str], Iterator[Move | Point]]]:
    """Name the hand schedules that are compared on an MTTKRP declaration.

    The program must be the declaration that ``mttkrp`` builds. Each
    candidate is ``((kind, label), trace)``, the form
    ``replay_candidates`` and ``best_feasible_candidate_by_replay`` take. A
    trace of kind ``"recompute"`` makes x again and is accepted by the
    default rule or one permitting x; one of kind ``"reuse"`` makes each x
    once and is accepted by every rule. The family holds statement order with
    and without release, every rank slab, every output tile of at most
    ``BOX_SIDE`` by ``BOX_SIDE`` that stores x first, every box of the same
    sizes that makes x again with w held for one (j,k) step, and the boxes of
    those sizes with at most four words that make x again with all words held
    to the end of the box. It is what was tried, not all that is possible.

    >>> p = mttkrp(2, 2, 2, 2)
    >>> labels = [label for (kind, label), trace in candidate_schedules(p)]
    >>> labels[:4], labels[-2:]
    (['statement order, store and release', 'statement order, retain x', 'rank slab 1', 'rank slab 2'], ['recompute x in 2x1', 'recompute x in 2x2'])
    >>> sorted({kind for (kind, label), trace in candidate_schedules(p)}), len(labels)
    (['recompute', 'reuse'], 16)
    """
    _check_mttkrp(program)
    rank, rows = program.extents["l"], program.extents["i"]
    boxes = [(r, c) for r in range(1, min(rows, BOX_SIDE) + 1)
             for c in range(1, min(program.extents["l"], BOX_SIDE) + 1)]
    once, again = "reuse", "recompute"  # Each x once, so every rule accepts the trace; x made again.
    return [
        ((once, "statement order, store and release"), schedule_in_statement_order(program, release_between_statements=True)),
        ((once, "statement order, retain x"), schedule_in_statement_order(program)),
        *[((once, f"rank slab {b}"), reuse_each_x_across_rows(program, b)) for b in range(1, rank + 1)],
        *[((once, f"store x, tile u {r}x{c}"), store_x_then_tile_u(program, r, c)) for r, c in boxes],
        *[((again if r < rows else once, f"recompute x in {r}x{c}, w per step"),
           recompute_x_in_box(program, r, c, hold={"w": "jk"})) for r, c in boxes],
        *[((again if r < rows else once, f"recompute x in {r}x{c}"),
           recompute_x_in_box(program, r, c)) for r, c in boxes if r * c <= 4],
    ]


def _best(measured: list[tuple[tuple[str, str], Replay | None]], capacity: int, kind: str):
    """Pick the least-cost trace of one kind that fits one capacity."""
    fitting = [(run.traffic, run.peak, run.updates, label) for (k, label), run in measured if k == kind and run.peak <= capacity]
    return min(fitting) if fitting else None


def _cost(run: Replay | None) -> str:
    """Describe one replayed trace at the requested capacity."""
    return "no fit" if run is None else f"{run.reads} reads, {run.writes} writes, peak {run.peak}, {run.updates} updates"


def demonstrate() -> None:
    """Print the hand schedules of both rules beside each other, the tiny threshold and the bounds."""
    from ..bounds import phase_bounds, phase_local_holds
    from ..exact import min_capacity_at_compulsory_traffic
    from ..graphs import each_intermediate_feeds_one_consumer
    from ..replay import replay
    from ..schedules import best_feasible_candidate_by_replay, emit_moves_for_grouped_updates, replay_candidates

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
    rules = "every rule" if each_intermediate_feeds_one_consumer(p) else "the strict rule"  # Each x is read once per row.
    print(f"{tiny.legal_orders:,} legal orders; exact threshold {tiny.capacity} under {rules}")
    print("Search witness:", replay(p, data, tiny.capacity, emit_moves_for_grouped_updates(p, [tiny.order])))
    for capacity in (10, 11):
        print(f"2^4 at S={capacity}: schedule | legal under | cost")
        for (kind, label), run in replay_candidates(p, data, capacity, candidate_schedules(p)):
            print(f"  {label} | {'every rule' if kind == 'reuse' else 'the default rule, or one permitting x'} | {_cost(run)}")
    large = mttkrp(8, 8, 8, 8)
    eight = {"t": [[[i + 2*j - k for k in range(8)] for j in range(8)] for i in range(8)],
             "v": [[j - l for l in range(8)] for j in range(8)], "w": [[k + 2*l for l in range(8)] for k in range(8)]}
    words = sum(tensor.size for tensor in large.tensors.values())
    measured = replay_candidates(large, eight, words, candidate_schedules(large))
    for capacity in (8, 9, 10, 11, 12, 13, 16, 26):
        print(f"8^4 at S={capacity}: best that repeats nothing | best that recomputes x | bounds of research note 4")
        cells = []
        for kind in ("reuse", "recompute"):
            best = _best(measured, capacity, kind)
            cells.append("no fit" if best is None else f"{best[3]}: {best[0]} transfers, peak {best[1]}, {best[2]} updates")
        once, mixed, _ = phase_bounds(large, "u", capacity)
        cells.append(f"{mixed.value} for every trace, {once.value} for each x made once")
        print("  " + " | ".join(cells))
    print("Reference, not a trace: upstream selects the fused group by comparing costs at S=10000 and extents 100000;")
    print("its continuous box (2,2,2,2) does 16 updates on 20 budgeted words, 4 of them i*l;")
    print("as a sequential trace that box moves 4416 words and needs 10, not the S=8 it was proposed for.")
    for budget in (None, 20):
        for bound in phase_bounds(large, "u", 8, budget=budget):
            print(f"8^4 at S=8, X={bound.budget}: lower bound {bound.value}, {bound.cap} updates per phase | {bound.scope}")
    for label, trace in [("recompute x in 4x1, w per step", recompute_x_in_box(large, 4, 1, hold={"w": "jk"})),
                         ("store x, tile u 2x2", store_x_then_tile_u(large, 2, 2))]:
        moves = tuple(trace)  # Each budget places its first cut relative to the beginning of the trace.
        print(f"Phase-local premise on {label}:", [phase_local_holds(large, "u", moves, 8, x) for x in (19, 20, 22)])

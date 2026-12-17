"""The fixed two-statement example and its three hand schedules, in research notes 2 and 4."""

from collections.abc import Iterator

from ..model import Access, Move, Point, Program, Statement, Word
from ..schedules import emit_moves_for_grouped_updates


def fusion(i: int, j: int, k: int) -> Program:
    """Declare h[i,j] reduced in k, then y[i] reduced in j using completed h.

    >>> p = fusion(2, 3, 5)
    >>> p.inputs, p.outputs, p.axes["h"], p.axes["y"]
    (('T', 'v', 'w'), ('y',), 'ijk', 'ij')
    """
    return Program(dict(i=i, j=j, k=k), (
        Statement(Access("T", "ijk"), Access("v", "k"), Access("h", "ij"), "k"),
        Statement(Access("h", "ij"), Access("w", "j"), Access("y", "i"), "j"),
    ), outputs=("y",))


def _check_fusion(program: Program) -> None:
    """Check that the program is the two-statement example this schedule was written for."""
    if not set("ijk") <= program.extents.keys() or not program.same_as(fusion(*(program.extents[a] for a in "ijk"))):
        raise ValueError("expected the two-statement example: h = sum_k T[i,j,k] v[k], then y = sum_j h[i,j] w[j]")


def consume_each_h(program: Program) -> Iterator[Move | Point]:
    """Preload both vectors; finish and immediately consume each h in i,j order.

    The program must be the declaration that ``fusion`` builds: the order below
    names its axes, so a look-alike on other letters is rejected.

    >>> from deinsum import replay
    >>> p = fusion(1, 1, 1)
    >>> replay(p, {"T": [[[2]]], "v": [3], "w": [5]}, 4, consume_each_h(p)).outputs
    {'y': [30]}
    """
    _check_fusion(program)
    order = []
    for i in range(program.extents["i"]):
        for j in range(program.extents["j"]):
            order.extend(program.point("h", i=i, j=j, k=k) for k in range(program.extents["k"]))
            order.append(program.point("y", i=i, j=j))
    vectors = (Word(name, (n,)) for name in ("v", "w") for n in range(program.tensors[name].size))
    return emit_moves_for_grouped_updates(program, [order], preload=vectors)


def recompute_h_in_place(program: Program) -> Iterator[Move | Point]:
    """Run the steps of one h twice while its operands are resident, then consume it.

    The program must be the declaration that ``fusion`` builds. The order is
    that of ``consume_each_h`` with the steps of h[0,0] run twice in a row.
    The repeated pass is legal only under the default rule or one permitting
    h, and it re-reads nothing: the trace has the reads and writes of
    ``consume_each_h`` and one more update per step of k.

    >>> from deinsum import replay
    >>> p = fusion(2, 2, 2)
    >>> data = {"T": [[[1, 2], [3, 4]], [[5, 6], [7, 8]]], "v": [2, -1], "w": [3, -2]}
    >>> replay(p, data, 7, recompute_h_in_place(p))
    Replay(outputs={'y': [-4, 0]}, reads=12, writes=2, peak=7, updates=14)
    """
    _check_fusion(program)
    order = []
    for i in range(program.extents["i"]):
        for j in range(program.extents["j"]):
            steps = [program.point("h", i=i, j=j, k=k) for k in range(program.extents["k"])]
            order.extend(steps)
            if (i, j) == (0, 0):
                order.extend(steps)
            order.append(program.point("y", i=i, j=j))
    vectors = (Word(name, (n,)) for name in ("v", "w") for n in range(program.tensors[name].size))
    return emit_moves_for_grouped_updates(program, [order], preload=vectors)


def recompute_h_after_split(program: Program) -> Iterator[Move | Point]:
    """Compute all of h in one group, then make each h again just before its consumer.

    The program must be the declaration that ``fusion`` builds. The split
    stores no h and the second group makes each h again from T and v, which
    the split released and it reads again. Each h has one consumer, so making
    it again costs more reads than storing it would. The order is accepted by
    the default rule or one permitting h; under ``False`` the emitter stores
    h at the split and replay rejects the repeated steps.

    >>> from deinsum import replay
    >>> p = fusion(2, 2, 2)
    >>> data = {"T": [[[1, 2], [3, 4]], [[5, 6], [7, 8]]], "v": [2, -1], "w": [3, -2]}
    >>> replay(p, data, 6, recompute_h_after_split(p))
    Replay(outputs={'y': [-4, 0]}, reads=22, writes=2, peak=6, updates=20)
    """
    _check_fusion(program)
    again = []
    for i in range(program.extents["i"]):
        for j in range(program.extents["j"]):
            again.extend(program.point("h", i=i, j=j, k=k) for k in range(program.extents["k"]))
            again.append(program.point("y", i=i, j=j))
    return emit_moves_for_grouped_updates(program, [program.points("h"), again])


# The order printed in research note 2. It can be replayed without the search.
TINY_WITNESS = (
    Point("h", (0, 0, 0)), Point("h", (0, 0, 1)),
    Point("h", (0, 1, 0)), Point("h", (0, 1, 1)),
    Point("y", (0, 0)), Point("y", (0, 1)),
    Point("h", (1, 0, 0)), Point("h", (1, 0, 1)), Point("y", (1, 0)),
    Point("h", (1, 1, 0)), Point("h", (1, 1, 1)), Point("y", (1, 1)),
)


def demonstrate() -> None:
    """Print the hand schedules under both rules and replay the retained threshold witness."""
    from ..exact import min_capacity_at_compulsory_traffic
    from ..graphs import each_intermediate_feeds_one_consumer
    from ..replay import replay
    from ..schedules import emit_moves_for_grouped_updates, schedule_in_statement_order

    p = fusion(2, 2, 2)
    inputs = {"T": [[[1, 2], [3, 4]], [[5, 6], [7, 8]]], "v": [2, -1], "w": [3, -2]}
    print("Materialized:", replay(p, inputs, 4, schedule_in_statement_order(p, release_between_statements=True)))
    print("Preloaded vectors:", replay(p, inputs, 7, consume_each_h(p)))
    result = min_capacity_at_compulsory_traffic(p)
    rules = "every rule" if each_intermediate_feeds_one_consumer(p) else "the strict rule"  # Each h has one consumer.
    print(f"{result.legal_orders} legal orders; threshold {result.capacity} words under {rules}")
    print("Retained witness:", replay(p, inputs, 6, emit_moves_for_grouped_updates(p, [TINY_WITNESS])))
    print("2^3: schedule | legal under | reads, writes, peak words, updates")
    for label, legal, trace in [
        ("consume each h", "every rule", consume_each_h(p)),
        ("recompute h in place", "the default rule, or one permitting h", recompute_h_in_place(p)),
        ("split, store and reload h", "every rule", schedule_in_statement_order(p, release_between_statements=True)),
        ("split, recompute h", "the default rule, or one permitting h", recompute_h_after_split(p)),
        ("six-word witness", "every rule", emit_moves_for_grouped_updates(p, [TINY_WITNESS])),
    ]:
        run = replay(p, inputs, sum(tensor.size for tensor in p.tensors.values()), trace)
        print(f"  {label} | {legal} | {run.reads}, {run.writes}, {run.peak}, {run.updates}")

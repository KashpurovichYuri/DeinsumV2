"""Bound sequential traffic by counting phases (research notes 1, 3 and 4)."""

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from fractions import Fraction
from math import prod

from .covers import WorkCap, uncovered_axes
from .model import Access, Move, Point, Program, Word  # Word and Move are named by the doctests below.

# A cover weights the three projections of a statement equally. The other adds the two factors of a
# product the statement reads and weights its direct operand twice.
THREE_PROJECTIONS = (Fraction(1, 2),) * 3
WITH_FACTORS = (Fraction(2, 3), Fraction(1, 3), Fraction(1, 3), Fraction(1, 3))
EVERY_TRACE = "every legal trace under every rule"


@dataclass(frozen=True)
class PhaseBound:
    """Report one lower bound on traffic and the phase count that gave it.

    In every trace of ``scope``, a counting phase holds at most ``cap``
    updates of the statement on a budget of ``budget`` words, and all but the
    last phase carry ``budget - capacity`` marks. Each mark is one transfer
    except the ``artificial`` ones, so ``value`` is the larger of
    ``compulsory`` and ``(budget - capacity) * full_phases - artificial``.

    >>> bound = PhaseBound(2498, 8, 22, 19, 215, 704, 512, "traces that make each x once")
    >>> (bound.budget - bound.capacity) * bound.full_phases - bound.artificial
    2498
    """

    value: int
    capacity: int
    budget: int
    cap: int
    full_phases: int
    compulsory: int
    artificial: int
    scope: str


def phase_bound(
    capacity: int, work: int, cap: Callable[[int], int], *, artificial: int = 0, floor: int = 0,
    budget: int | None = None, scope: str = "",
) -> PhaseBound:
    """Bound traffic below by counting phases of at most ``cap(X)`` updates on a budget of ``X`` words.

    All but the last counting phase carry ``X - capacity`` marks, and each mark
    is a transfer except for the ``artificial`` ones. So the ``work`` updates
    need ``(X - S) * (ceil(work / cap(X)) - 1) - artificial`` transfers, and
    no estimate lowers the compulsory ``floor``. Without a ``budget`` every
    integer above the capacity is tried, up to the first whose cap reaches all
    the work: past it one phase suffices and the count adds nothing. ``cap``
    must never fall as the budget rises and must reach the work at some
    budget, or this search never ends; a budget whose cap is zero gives no
    count.

    >>> from fractions import Fraction
    >>> half = WorkCap.from_weights((Fraction(1, 2),) * 3)
    >>> phase_bound(8, 512, half.floor, floor=192, scope=EVERY_TRACE)
    PhaseBound(value=374, capacity=8, budget=19, cap=15, full_phases=34, compulsory=192, artificial=0, scope='every legal trace under every rule')
    """
    if type(capacity) is not int or capacity < 0 or any(type(n) is not int or n < 0 for n in (work, floor, artificial)):
        raise ValueError("capacity, work, floor and artificial charges are nonnegative integers")
    if budget is not None and (type(budget) is not int or budget <= capacity):
        raise ValueError("the projection budget must be an integer greater than capacity")

    def at(x: int) -> PhaseBound:
        """Evaluate the count at one integer budget."""
        limit = cap(x)
        full = max(0, -(-work // limit) - 1) if limit else 0
        return PhaseBound(max(floor, (x - capacity) * full - artificial), capacity, x, limit, full, floor, artificial, scope)

    if budget is not None:
        return at(budget)
    x = capacity + 1
    best = at(x)
    while cap(x) < work:
        x += 1
        candidate = at(x)
        if candidate.value > best.value:
            best = candidate
    return best


def phase_bounds(
    program: Program, statement: str, capacity: int, *, budget: int | None = None,
) -> tuple[PhaseBound, ...]:
    """Lower-bound traffic for one statement at one capacity, each bound with the traces it covers.

    Any trace is cut into counting phases of ``X - S`` marks, where a mark is
    a load or the first creation of an output word of ``statement``. The
    declaration decides which counts exist. Without a ``budget`` each is
    taken at its strongest integer budget; with one, all are taken there, to
    compare the counts before changing the budget.

    - The three projections of the statement cover its domain with half
      weights. This counts every creation of a projected intermediate, so
      under permission it covers only a trace that makes each one once.
    - If the statement reads exactly one produced tensor, made in one step
      from two inputs, and writes a final output, its updates split into
      those whose product was made in the phase and those whose product came
      from an earlier one. The two counts add, and the bound covers every
      legal trace. A destination created at step zero is a mark only when
      its final store pays for it, so a statement writing an intermediate has
      the three-projection count alone.
    - The same structure gives a stronger count that holds only while every
      consumed product is made in its consumer's phase at that budget;
      ``phase_local_holds`` checks a trace for it.

    >>> from deinsum import gemm, mttkrp
    >>> [(b.value, b.budget) for b in phase_bounds(mttkrp(8, 8, 8, 8), "u", 8)]
    [(2498, 22), (1551, 19), (3212, 19)]
    >>> phase_bounds(gemm(8, 8, 8), "C", 8)[0].value
    374
    >>> [b.value for b in phase_bounds(mttkrp(8, 8, 8, 8), "u", 8, budget=20)]
    [2368, 1488, 3060]
    """
    bounds = [_three_projections(program, statement, capacity, budget)]
    work = prod(program.extents[axis] for axis in program.axes[statement])
    product = _one_step_product(program, statement)
    if product is not None:
        local, incoming = WorkCap.from_weights(WITH_FACTORS), WorkCap.from_weights(THREE_PROJECTIONS)
        conditional = (f"only a trace whose every consumed {product.name} is made in its consumer's counting phase "
                       "at this budget, as phase_local_holds checks")
        bounds.append(phase_bound(capacity, work, lambda x: local.floor(x) + incoming.floor(x), budget=budget,
                                  floor=program.compulsory, scope=EVERY_TRACE))
        bounds.append(phase_bound(capacity, work, local.floor, budget=budget, floor=program.compulsory, scope=conditional))
    return tuple(bounds)


def _one_step_product(program: Program, statement: str) -> Access | None:
    """Return the product of a consumer that the two product counts apply to, or None when they do not.

    The consumer reads exactly one produced tensor, made in one step from two
    inputs, and writes a final output: a destination created at step zero is
    then a mark that its final store pays for. The direct operand, the two
    factors and the destination cover each axis of the consumer's domain.
    """
    consumer = program.statements[statement]
    read = [access for access in (consumer.left, consumer.right) if access.name in program.statements]
    if len(read) != 1:
        return None
    product = read[0]
    maker = program.statements[product.name]
    factors = (maker.left, maker.right)
    direct = consumer.right if product == consumer.left else consumer.left
    if (consumer.output.name not in program.outputs or maker.reduction
            or not all(factor.name in program.inputs for factor in factors)
            or uncovered_axes(program.axes[statement], (direct, *factors, consumer.output), WITH_FACTORS)):
        return None
    return product


def three_projection_bound(program: Program, statement: str, capacity: int, *, budget: int | None = None) -> int:
    """Lower-bound total traffic using one statement with a three-projection cover.

    Project the update set onto the left operand, right operand and result.
    Require distinct arrays and each domain axis in at least two accesses.
    Half weight on each projection then covers each axis with weight at least
    one. With at most X distinct addresses in total, the geometric-mean
    bound gives at most floor((X/3)**(3/2)) updates per phase. The default
    X=3S minimizes the continuous intensity bound; ``phase_bounds`` takes the
    strongest integer budget. Every creation of a projected intermediate is a
    marked charge and is subtracted: this is the compute-once count, so under
    ``False`` it covers every legal trace, and under permission only a trace
    that makes each such intermediate once. A first creation of an output is
    covered by its final store, and every load is a mark. All but the last
    phase have X-S marks, and estimates cannot lower the compulsory floor.

    >>> from deinsum import gemm, mttkrp
    >>> three_projection_bound(gemm(8, 8, 8), "C", 8)
    368
    >>> three_projection_bound(mttkrp(8, 8, 8, 8), "u", 8, budget=20)
    2368
    """
    return _three_projections(program, statement, capacity, 3 * capacity if budget is None else budget).value


def _three_projections(program: Program, statement: str, capacity: int, budget: int | None) -> PhaseBound:
    """Count the updates of one statement on its three projections at one budget, or at the strongest."""
    if type(capacity) is not int or capacity < 3:
        raise ValueError("the three distinct words require capacity of at least three")
    if statement not in program.statements:
        raise ValueError(f"unknown statement {statement!r}; the program declares {tuple(program.statements)}")
    consumer = program.statements[statement]
    if len({access.name for access in consumer.accesses}) != 3 or uncovered_axes(program.axes[statement], consumer.accesses, THREE_PROJECTIONS):
        raise ValueError("statement does not admit the three distinct half-weight projections")
    work = prod(program.extents[axis] for axis in program.axes[statement])
    marked = [access.name for access in consumer.accesses if access.name in program.statements and access.name not in program.outputs]
    scope = EVERY_TRACE if not marked else (
        f"every legal trace under the strict rule, and elsewhere only a trace that makes each {', '.join(marked)} once")
    return phase_bound(capacity, work, WorkCap.from_weights(THREE_PROJECTIONS).floor, floor=program.compulsory,
                       artificial=sum(program.tensors[name].size for name in marked), budget=budget, scope=scope)


def phase_local_holds(
    program: Program, statement: str, trace: Iterable[Move | Point], capacity: int, budget: int,
) -> bool:
    """Test whether a trace makes every consumed product in the consumer's counting phase.

    Cut the trace before each ``(budget - capacity + 1)``th mark since phase
    entry, counting from the start of the trace, where a mark is a load or the
    first creation of an output word of ``statement``. The statement must be
    one for which ``phase_bounds`` forms the conditional count: it reads
    exactly one produced tensor, a product made in one step from two inputs,
    and writes a final output. Report whether every update of the statement
    finds its product made in the update's own phase. If so, the conditional
    bound of ``phase_bounds`` at this budget covers the trace. The trace
    itself is checked only by ``replay``.

    >>> from deinsum import mttkrp
    >>> eight = mttkrp(8, 1, 1, 1)
    >>> trace = [Move("load", Word("v", (0, 0))), Move("load", Word("w", (0, 0)))]
    >>> for row in range(8):
    ...     trace += [Move("load", Word("t", (row, 0, 0))), Point("x", (0, 0, 0)), Point("u", (row, 0, 0, 0)),
    ...                Move("store", Word("u", (row, 0))), Move("drop", Word("u", (row, 0))),
    ...                Move("drop", Word("t", (row, 0, 0)))]
    >>> [phase_local_holds(eight, "u", trace, 8, budget) for budget in (19, 20, 22)]
    [False, True, True]
    """
    if statement not in program.statements:
        raise ValueError(f"unknown statement {statement!r}; the program declares {tuple(program.statements)}")
    if type(capacity) is not int or capacity < 0 or type(budget) is not int or budget <= capacity:
        raise ValueError("capacity must be nonnegative and the budget an integer greater than it")
    consumer = program.statements[statement]
    read = {access.name for access in (consumer.left, consumer.right) if access.name in program.statements}
    if len(read) != 1:
        raise ValueError(f"{statement} reads {len(read)} produced tensors; the phase-local count needs exactly one product")
    product = _one_step_product(program, statement)
    if product is None:  # No conditional count exists, so no verdict could certify this trace.
        raise ValueError(f"{statement} has no phase-local count: it needs a product made in one step from two inputs, "
                         "a destination that is a final output, and four projections covering its axes")
    product = product.name
    phase, marks, made = 0, 0, {}
    for op in trace:
        words = program.words(op) if isinstance(op, Point) else None
        mark = (isinstance(op, Move) and op.action == "load") or (
            words is not None and op.statement == statement and program.reduction_step(op) == 0)
        if mark and marks == budget - capacity:
            phase, marks = phase + 1, 0
        if words is not None:
            if op.statement == product:
                made[words[2]] = phase
            elif op.statement == statement:
                operand = words[0] if words[0].array == product else words[1]
                if made.get(operand) != phase:
                    return False
        if mark:
            marks += 1
    return True

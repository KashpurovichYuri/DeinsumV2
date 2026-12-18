"""Bound sequential traffic by counting phases (research notes 1, 3 and 4)."""

from collections import defaultdict
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from fractions import Fraction
from math import prod

from .covers import WorkCap, uncovered_axes
from .model import Access, Move, Point, Program, Statement, Word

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
    - For a final output reading a reduction-free product of two inputs and one
      direct input, map the factors through the product's ordered dimensions
      into the consumer's coordinates. If the direct input, mapped factors
      and output cover the domain with weights (2/3, 1/3, 1/3, 1/3), bound
      the updates using products made in this phase. Sum weights on the
      same tensor: only the union of its addresses is charged. Add the
      three-projection cap for incoming products to cover every legal trace.
      The mandatory output store pays for a first creation; this argument
      gives no extra count for an intermediate destination or a failed cover.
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
    consumer = _three_projection_statement(program, statement, capacity)
    bounds = [_three_projections(program, consumer, capacity, budget)]
    product_cap = _local_product_cap(program, consumer)
    if product_cap is not None:
        product, local = product_cap
        work = prod(program.extents[axis] for axis in program.axes[statement])
        incoming = WorkCap.from_weights(THREE_PROJECTIONS)
        conditional = (f"only a trace whose every consumed {product} is made in its consumer's counting phase "
                       "at this budget, as phase_local_holds checks")
        bounds.append(phase_bound(capacity, work, lambda x: local.floor(x) + incoming.floor(x), budget=budget,
                                  floor=program.compulsory, scope=EVERY_TRACE))
        bounds.append(phase_bound(capacity, work, local.floor, budget=budget, floor=program.compulsory, scope=conditional))
    return tuple(bounds)


def _local_product_cap(program: Program, consumer: Statement) -> tuple[str, WorkCap] | None:
    """Derive the product name and local work cap from the factor accesses charged in its consumer's phase."""
    read = [access for access in (consumer.left, consumer.right) if access.name in program.statements]
    if len(read) != 1 or consumer.output.name not in program.outputs:
        return None
    product = read[0]
    maker = program.statements[product.name]
    factors = (maker.left, maker.right)
    direct = consumer.right if product == consumer.left else consumer.left
    if maker.reduction or any(factor.name not in program.inputs for factor in factors):
        return None

    # Dimension h of the read selects dimension h of the producer's output,
    # even when the two statements use different axis names or permutations.
    rename = dict(zip(maker.output.axes, product.axes, strict=True))
    mapped = tuple(Access(factor.name, "".join(rename[a] for a in factor.axes)) for factor in factors)
    projections = (direct, *mapped, consumer.output)
    if uncovered_axes(program.axes[consumer.output.name], projections, WITH_FACTORS):
        return None

    # Each role's image is contained in its tensor's union of charged addresses.
    # Apply AM–GM to those disjoint unions only after checking the role cover.
    tensor_weights = defaultdict(Fraction)
    for access, weight in zip(projections, WITH_FACTORS, strict=True):
        tensor_weights[access.name] += weight
    return product.name, WorkCap.from_weights(tensor_weights.values())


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
    consumer = _three_projection_statement(program, statement, capacity)
    return _three_projections(program, consumer, capacity, 3 * capacity if budget is None else budget).value


def _three_projection_statement(program: Program, statement: str, capacity: int) -> Statement:
    """Require a consumer whose three distinct half-weight projections cover its domain and fit an update."""
    if type(capacity) is not int or capacity < 3:
        raise ValueError("the three distinct words require capacity of at least three")
    if statement not in program.statements:
        raise ValueError(f"unknown statement {statement!r}; the program declares {tuple(program.statements)}")
    consumer = program.statements[statement]
    if len({access.name for access in consumer.accesses}) != 3 or uncovered_axes(program.axes[statement], consumer.accesses, THREE_PROJECTIONS):
        raise ValueError("statement does not admit the three distinct half-weight projections")
    return consumer


def _three_projections(program: Program, consumer: Statement, capacity: int, budget: int | None) -> PhaseBound:
    """Count the updates of a covered statement at one budget, or at the strongest."""
    work = prod(program.extents[axis] for axis in program.axes[consumer.output.name])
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
    exactly one produced tensor, a reduction-free product of two inputs,
    and writes a final output, with both its three projections and the
    composed factor projections covering its domain. Report whether every update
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
    consumer = _three_projection_statement(program, statement, capacity)
    if type(budget) is not int or budget <= capacity:
        raise ValueError("the projection budget must be an integer greater than capacity")
    product_cap = _local_product_cap(program, consumer)
    if product_cap is None:
        raise ValueError(f"{statement} has no phase-local count: it needs exactly one product of two inputs "
                         "with no reduction axes, a final output, and composed projections covering its axes")
    product, _ = product_cap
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

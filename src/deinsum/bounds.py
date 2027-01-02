"""Bound sequential traffic by counting phases (research notes 1, 3, 4 and 5)."""

from collections.abc import Iterable, Sequence, Set
from dataclasses import dataclass, field, replace
from fractions import Fraction
from itertools import product
from math import ceil, prod

from .covers import Cover, FaceSumWorkCap, HalfPowerWorkCap, MonomialWorkCap, WorkCap, cover_family, tensor_weights, uncovered_axes
from .model import Access, Move, Point, Program, Statement, Word

# A cover weights the three projections of a statement equally; the standalone three-projection count takes it.
THREE_PROJECTIONS = (Fraction(1, 2),) * 3


class UnsupportedProof(ValueError):
    """Signal a missing structural proof rule, not a failed certificate check."""


@dataclass(frozen=True)
class PhaseLocal:
    """Name a phase-local premise: every consumed word of ``product`` is made in its consumer's counting phase at ``budget`` words.

    >>> PhaseLocal("x", 19)
    PhaseLocal(product='x', budget=19)
    """

    product: str
    budget: int


@dataclass(frozen=True)
class Scope:
    """Name the traces a count covers, as data rather than a sentence.

    A count covers every legal trace under a rule when that rule permits
    none of ``made_once`` to repeat and ``phase_local`` is ``None``
    (``covers``); under the strict rule that is every count without a
    phase-local premise. Outside the strict rule a count with ``made_once``
    covers only a trace that makes each of them once. Under every rule a
    count with ``phase_local`` covers only a trace meeting that premise,
    which ``phase_local_holds`` tests. The rule is not a field: it is what
    ``covers`` answers for a rule, and a field repeating it could disagree
    with the tensors made once.

    >>> from deinsum import mttkrp
    >>> once, mixed, local = phase_bounds(mttkrp(8, 8, 8, 8), "u", 8)
    >>> [(b.scope.made_once, b.scope.phase_local) for b in (once, mixed, local)]
    [(('x',), None), ((), None), ((), PhaseLocal(product='x', budget=19))]
    >>> [b.scope.covers(frozenset({"x"})) for b in (once, mixed, local)]
    [False, True, False]
    >>> str(local.scope)
    "only a trace whose every consumed x is made in its consumer's counting phase at this budget, as phase_local_holds checks"
    >>> mixed.scope.covers({"x": True})
    Traceback (most recent call last):
        ...
    ValueError: pass the names a rule permits to repeat, as resolve_rule returns them, not the rule mapping
    """

    made_once: tuple[str, ...] = ()
    phase_local: PhaseLocal | None = None

    def covers(self, permitted: Set[str]) -> bool:
        """Return whether every legal trace under a rule permitting ``permitted`` to repeat satisfies the scope."""
        if not isinstance(permitted, Set):
            raise ValueError("pass the names a rule permits to repeat, as resolve_rule returns them, not the rule mapping")
        return self.phase_local is None and not any(name in self.made_once for name in permitted)

    def __str__(self) -> str:
        """Describe the covered traces without assuming a particular report's rule."""
        clauses = []
        if self.made_once:
            clauses.append(f"every legal trace under the strict rule, and elsewhere only a trace that makes each "
                           f"{', '.join(self.made_once)} once")
        if self.phase_local is not None:
            clauses.append(f"only a trace whose every consumed {self.phase_local.product} is made in its consumer's counting "
                           "phase at this budget, as phase_local_holds checks")
        return ", and ".join(clauses) if clauses else "every legal trace under every rule"


EVERY_TRACE = Scope()  # The scope of a count that needs no premise: every legal trace under every rule.


@dataclass(frozen=True)
class ChargedClass:
    """List the accesses a count charges together under one certified cover, and that cover's floor at the count's budget.

    A count of a statement's own phases charges the statement's accesses; a
    group's count charges each member's under its own cover, one class per
    member. A consumer's supply classes charge, for a product made in the
    consumer's counting phase, the direct input, the product's two factors
    and the output, each factor mapped through ``correspondence``, which
    pairs every dimension of the producer's output with the axis of the
    consumer's read that selects it; and, for a product made in an earlier
    phase, the consumer's own accesses. ``cover`` gives one weight per
    access of ``roles``, and the count's ``cap`` is the sum of the ``cap``
    of its classes. ``charged`` lists the weights summed by tensor within
    this class, not across classes with separate budgets.

    >>> from deinsum import gemm, mttkrp
    >>> (count,) = phase_bounds(gemm(8, 8, 8), "C", 8)
    >>> [(c.roles, c.cap) for c in count.classes]
    [((Access(name='A', axes='ik'), Access(name='B', axes='kj'), Access(name='C', axes='ij')), 15)]
    >>> made, arriving = phase_bounds(mttkrp(8, 8, 8, 8), "u", 8)[1].classes
    >>> (made.correspondence, made.cap), (arriving.roles, arriving.cap)
    (((('j', 'j'), ('k', 'k'), ('l', 'l')), 14), ((Access(name='t', axes='ijk'), Access(name='x', axes='jkl'), Access(name='u', axes='il')), 15))
    """

    roles: tuple[Access, ...]
    cover: Cover
    cap: int
    correspondence: tuple[tuple[str, str], ...] = ()
    charged: tuple[tuple[str, Fraction], ...] = field(init=False)

    def __post_init__(self) -> None:
        """Record the tensor shares used for the cap alongside the access weights."""
        object.__setattr__(self, "charged", tensor_weights(self.roles, self.cover.weights))


@dataclass(frozen=True)
class Stop:
    """Explain where the search stopped and how many traffic terms it evaluated.

    ``rule`` names the argument: ``stated budget`` when the caller chose the
    budget; ``work fits one phase`` when the cap reaches the work; ``envelope`` when the
    upper estimate ``U(X) - A`` of every later budget, non-increasing from
    ``through`` on, has fallen to the best count, with ``estimate`` enclosing
    it there; ``closed form`` for linear caps when ``C (S - 1) >= 2k`` makes
    the last budget below the work a maximizer; and ``right ends`` when each
    count step's right end was taken in descending order until the affine
    estimate or the first usable budget ended the walk. ``through`` is the
    stopping budget, which may differ from the maximizing budget.
    ``evaluated`` counts only budgets at which the traffic term was
    computed, excluding zero-cap probes for positive work and a right
    end used only to stop. At zero work the first budget's zero cap
    holds the work, and its term is counted.

    >>> Stop("envelope", 6, 9, (Fraction(38, 1), Fraction(39, 1)))
    Stop(rule='envelope', evaluated=6, through=9, estimate=(Fraction(38, 1), Fraction(39, 1)))
    """

    rule: str
    evaluated: int
    through: int
    estimate: tuple[Fraction, Fraction] | None = None


STATED = "stated budget"
FITS = "work fits one phase"
ENVELOPE = "envelope"
CLOSED_FORM = "closed form"
RIGHT_ENDS = "right ends"


@dataclass(frozen=True)
class PhaseBound:
    """Report one lower bound on traffic and the phase count that gave it.

    In every trace of ``scope``, a counting phase holds at most ``cap``
    updates of the statement on a budget of ``budget`` words, and all but the
    last phase carry ``budget - capacity`` marks. Each mark is one transfer
    except the ``artificial`` ones, so ``term`` is ``(budget - capacity) *
    full_phases - artificial`` and ``value`` is the larger of ``compulsory``
    and ``term``. ``charged`` names each tensor whose addresses a phase
    charges with the weight it receives from ``cover``, the certified cover
    the count used, and ``stop`` justifies the budget. When several
    statements are counted together, ``covers`` holds one certified cover per
    statement, ``cover`` is ``None`` and ``cap`` is the sum of their caps at
    the one budget. ``classes`` lists, per
    cap, the accesses it charges under its cover with that cover's floor at
    the budget. ``charged`` concatenates their tensor shares in class order;
    ``last_phase`` is the work left after filling ``full_phases`` to the
    cap, not an observed phase size in a particular trace.

    >>> bound = PhaseBound(2498, 8, 22, 19, 215, 704, 512, Scope(made_once=("x",)), 11)
    >>> bound.term, bound.last_phase, PhaseBound(704, 8, 12, 64, 7, 704, 0, EVERY_TRACE, 64).term
    (2498, 11, 28)
    """

    value: int
    capacity: int
    budget: int
    cap: int
    full_phases: int
    compulsory: int
    artificial: int
    scope: Scope
    last_phase: int
    charged: tuple[tuple[str, Fraction], ...] = ()
    cover: Cover | None = None
    stop: Stop | None = None
    covers: tuple[Cover, ...] = ()
    classes: tuple[ChargedClass, ...] = ()
    lineage_marks: tuple[str, ...] = field(default=(), repr=False)
    terminal_marks: tuple[str, ...] = field(default=(), repr=False)

    @property
    def term(self) -> int:
        """Return the capacity term alone, before the compulsory floor raises it."""
        return (self.budget - self.capacity) * self.full_phases - self.artificial


def phase_bound(
    capacity: int, work: int, caps: Sequence[WorkCap | MonomialWorkCap | HalfPowerWorkCap | FaceSumWorkCap], *, artificial: int = 0, floor: int = 0,
    budget: int | None = None, scope: Scope = EVERY_TRACE, charged: tuple[tuple[str, Fraction], ...] = (), cover: Cover | None = None,
    covers: tuple[Cover, ...] = (), classes: Sequence[tuple[Sequence[Access], Cover, Sequence[tuple[str, str]]]] = (),
    lineage_marks: tuple[str, ...] = (), terminal_marks: tuple[str, ...] = (),
) -> PhaseBound:
    """Bound traffic below by counting phases of at most the caps' work on a budget of ``X`` words.

    A phase holds at most the sum of the exact floors of the ``caps`` at
    ``X``. A polynomial cap is one class, floored after summing its terms.
    All but the last counting phase carry ``X - capacity`` marks, and
    each mark is a transfer except for the ``artificial`` ones. So the
    ``work`` updates need ``(X - S) * (ceil(work / cap(X)) - 1) - artificial``
    transfers, and no estimate lowers the compulsory ``floor``. ``scope``
    names the traces the count covers. An artificial correction must
    either name tensors made once in scope, or name selected lineages
    for which a separate proof charges exactly one root per address
    even when other executions repeat, or first-terminal writer marks
    for which a separate proof charges a unique first execution per address.
    Neither of the latter premises restricts recomputation. The counting optimizer trusts the supplied caps and
    correction; the structural certificate must establish them. ``classes`` lists, per cap, the accesses it charges
    under its cover. Without a ``budget`` maximize ``term`` before the
    compulsory floor raises it, even when every term is below that floor.
    Keep the first maximizing budget the rule reaches; ``stop`` says why
    none past it is stronger.
    Caps all linear in the budget are settled by ``_linear``. Otherwise the
    envelope ``U(X) = W (X - S) / (chi(X) - k)`` bounds every count, since
    ``c >= chi - k`` where the denominator is positive, and is non-increasing once
    ``sum_j C_j X**(alpha_j - 1) (alpha_j S - (alpha_j - 1) X) <= 0``; the
    scan ends when ``U(X) - A`` has fallen to the best count. Its quantities
    are sums of roots of rationals, so each is enclosed between rationals
    certified by integer powers, and the enclosure is kept in the stop. The
    caps must never fall as the budget rises and must reach the work at some
    budget. For positive work, skip zero-cap budgets and refuse an
    explicitly requested one: no phase could hold even one update.

    >>> from fractions import Fraction
    >>> half = WorkCap.from_weights((Fraction(1, 2),) * 3)
    >>> count = phase_bound(8, 512, (half,), floor=192, scope=EVERY_TRACE)
    >>> (count.value, count.budget, count.stop.rule, count.stop.through, count.stop.estimate[1] <= 374)
    (374, 19, 'envelope', 28, True)
    """
    if type(capacity) is not int or capacity < 0 or any(type(n) is not int or n < 0 for n in (work, floor, artificial)):
        raise ValueError("capacity, work, floor and artificial charges are nonnegative integers")
    if not caps:
        raise ValueError("a phase count needs at least one work cap")
    if budget is not None and (type(budget) is not int or budget <= capacity):
        raise ValueError("the projection budget must be an integer greater than capacity")
    if (not isinstance(lineage_marks, tuple) or any(not isinstance(name,str) or not name for name in lineage_marks)
            or len(set(lineage_marks)) != len(lineage_marks)
            or set(lineage_marks) & set(scope.made_once)):
        raise ValueError("selected lineage marks must name distinct tensors outside the made-once premise")
    if (not isinstance(terminal_marks,tuple) or any(not isinstance(name,str) or not name for name in terminal_marks)
            or len(set(terminal_marks))!=len(terminal_marks)
            or set(terminal_marks)&(set(scope.made_once)|set(lineage_marks))):
        raise ValueError("first-terminal marks must name distinct tensors outside other marking premises")
    if artificial and not (scope.made_once or lineage_marks or terminal_marks):
        raise ValueError("a count with artificial charges needs a scope naming the tensors a trace makes once or a selected-lineage or first-terminal proof")

    def cap(x: int) -> int:
        """Sum the exact floors of the caps at one budget."""
        return sum(limit.floor(x) for limit in caps)

    def at(x: int, stop: Stop | None) -> PhaseBound:
        """Evaluate the count at one integer budget."""
        limit = cap(x)
        full = max(0, -(-work // limit) - 1) if limit else 0
        return PhaseBound(max(floor, (x - capacity) * full - artificial), capacity, x, limit, full, floor, artificial, scope,
                          work - limit * full, charged, cover, stop, covers, lineage_marks=lineage_marks,terminal_marks=terminal_marks)

    def certify(count: PhaseBound) -> PhaseBound:
        """Attach the individual projection floors and charges at the selected budget only."""
        if not classes:
            return count
        listed = tuple(ChargedClass(tuple(roles), choice, limit.floor(count.budget), tuple(correspondence))
                       for (roles, choice, correspondence), limit in zip(classes, caps, strict=True))
        return replace(count, classes=listed, charged=tuple(entry for part in listed for entry in part.charged))

    if budget is not None:
        if work and not cap(budget):
            raise ValueError("a zero work cap cannot certify a phase for positive work")
        return certify(at(budget, Stop(STATED, 1, budget)))
    # Grouped half-power caps must be rounded as one class. Flatten only
    # the continuous envelope, never the integer work count.
    monomials = tuple(m for limit in caps
                      for m in (limit.monomials if isinstance(limit, (HalfPowerWorkCap, FaceSumWorkCap)) else (limit,)))
    if all(limit.exponent == 1 for limit in monomials):
        return certify(_linear(capacity, work, artificial, monomials, cap, at))
    x = capacity + 1
    while work and not cap(x):
        x += 1
    best = candidate = at(x, None)
    evaluated = 1
    while candidate.cap < work:
        x += 1
        candidate = at(x, None)
        evaluated += 1
        if candidate.term > best.term:
            best = candidate
        fallen = _fallen_estimate(monomials, capacity, work, artificial, x, best.term, classes=len(caps))
        if fallen is not None:
            return certify(replace(best, stop=Stop(ENVELOPE, evaluated, x, fallen)))
    return certify(replace(best, stop=Stop(FITS, evaluated, x)))


def _fallen_estimate(caps: Sequence[WorkCap | MonomialWorkCap], capacity: int, work: int, artificial: int, x: int, best: int, *, classes: int) -> tuple[Fraction, Fraction] | None:
    """Enclose ``U(x) - A`` when the envelope is non-increasing from ``x`` and the enclosure has fallen to ``best``; else ``None``."""
    low = high = slope = Fraction(0)
    for limit in caps:
        lo, hi = limit.enclosure(x)
        factor = limit.exponent * capacity - (limit.exponent - 1) * x
        low, high = low + lo, high + hi
        slope += (hi if factor >= 0 else lo) * factor / x
    k = classes
    if slope > 0 or low - k <= 0:
        return None
    span = Fraction(work * (x - capacity))
    estimate = span / (low - k) - artificial
    return (span / (high - k) - artificial, estimate) if estimate <= best else None


def _linear(capacity: int, work: int, artificial: int, caps: Sequence[WorkCap | MonomialWorkCap], cap, at) -> PhaseBound:
    """Take the strongest count of caps that are all linear in the budget: a closed form, or the right ends of the count steps.

    With ``c(X) = sum floor(C_j X)`` and ``C = sum C_j`` over ``k`` caps,
    ``C X - k < c(X) <= C X``. Any budget of count ``p`` therefore satisfies
    ``V(X) < (W + k p) / C - S p - A``, a bound affine in ``p``. When
    ``C (S - 1) >= 2k`` it decreases in ``p`` and is below the count at the
    last budget ``X1 - 1`` below the work, which is then the maximizer, and
    ``X1`` is found by bisection between ``W / C`` and ``(W + k) / C``.
    Otherwise the right end of each count step is taken, from the last
    budget below the work, and the same bound ends the walk once it falls to
    the best count so far, which it does whenever ``S >= k / C``; the walk
    itself ends at the first budget, since each step moves to a smaller
    budget. The constants are enclosed, so each test is certified by its
    lower bound and a walk is never cut short of a budget that could win.

    >>> from fractions import Fraction
    >>> control = WorkCap.from_weights((Fraction(1, 2), Fraction(1, 2)))  # chi(X) = X / 2.
    >>> count = phase_bound(8, 512, (control,))  # 1015 at X=1023: the closed form.
    >>> (count.value, count.budget, count.stop.rule, count.stop.evaluated)
    (1015, 1023, 'closed form', 1)
    """
    k = len(caps)
    enclosed = [limit.enclosure(Fraction(1)) for limit in caps]
    low = sum((lo for lo, _ in enclosed), Fraction(0))
    high = sum((hi for _, hi in enclosed), Fraction(0))
    # X1 = min{X > S : c(X) >= W} lies in [ceil(W / high), ceil((W + k) / low)].
    lower, upper = max(capacity + 1, ceil(Fraction(work) / high)), ceil(Fraction(work + k) / low)
    if upper <= capacity:
        return at(capacity + 1, Stop(FITS, 1, capacity + 1))
    while lower < upper:
        middle = (lower + upper) // 2
        if cap(middle) >= work:
            upper = middle
        else:
            lower = middle + 1
    if lower - 1 <= capacity or cap(lower - 1) == 0:
        return at(lower, Stop(FITS, 1, lower))  # One phase holds the work, or no budget below it holds an update.
    best = at(lower - 1, Stop(CLOSED_FORM, 1, lower - 1))
    if low * (capacity - 1) >= 2 * k:
        return best
    decreasing = capacity * low >= k
    evaluated, candidate = 1, best
    while True:
        p = candidate.full_phases
        # The next count step to the left has c(X) * (p + 1) < W; c(X) >= C X - k bounds its left end from above.
        y = ceil((Fraction(work, p + 1) + k) / low)
        while y > capacity + 1 and cap(y - 1) * (p + 1) >= work:
            y -= 1
        if y - 1 <= capacity or cap(y - 1) == 0:
            return replace(best, stop=Stop(RIGHT_ENDS, evaluated, candidate.budget))
        x = y - 1
        following = ceil(Fraction(work, cap(x))) - 1
        if decreasing and Fraction(work + k * following) / low - capacity * following - artificial <= best.term:
            return replace(best, stop=Stop(RIGHT_ENDS, evaluated, x))
        candidate = at(x, None)
        evaluated += 1
        if candidate.term > best.term:
            best = candidate


def _marked(program: Program, accesses: Iterable[Access]) -> tuple[list[str], int, Scope]:
    """Name the intermediates whose creation a phase charges artificially, their word count and the scope that implies."""
    marked = list(dict.fromkeys(access.name for access in accesses if access.name in program.intermediates))
    return marked, sum(program.tensors[name].size for name in marked), Scope(made_once=tuple(marked))


def cover_counts(
    program: Program, statement: str, capacity: int, *, budget: int | None = None, solver=None,
) -> tuple[PhaseBound, ...]:
    """Count the phases of one statement under every certified cover of its domain, the strongest first.

    The covers come from the statement's incidence: the optimal cover a
    proposer answers, checked exactly, and the equal half weights when they
    cover. Each is checked on the accesses and its weights summed by tensor,
    so a tensor read twice is charged once for the union of its addresses.
    A creation of an intermediate destination or operand is a mark no
    transfer pays for; it is charged artificially and subtracted, which
    holds exactly when that intermediate is made once. Ties keep the optimal
    cover first. Without a cover, the result is empty. It is the group count
    (``group_counts``) of a group of one statement.

    >>> from deinsum import gemm, mttkrp
    >>> [(b.value, b.budget, b.cover.exponent) for b in cover_counts(mttkrp(8, 8, 8, 8), "u", 8)]
    [(2498, 22, Fraction(3, 2))]
    >>> [(b.value, b.charged) for b in cover_counts(gemm(8, 8, 8), "C", 8, budget=24)]
    [(368, (('A', Fraction(1, 2)), ('B', Fraction(1, 2)), ('C', Fraction(1, 2))))]
    """
    return group_counts(program, (statement,), capacity, budget=budget, solver=solver)


def _post_update_reads(program: Program, statement: Statement) -> tuple[str, ...]:
    """Name operand storage written in place before this statement."""
    prior = tuple(program.statements)[:tuple(program.statements).index(statement.output.name)]
    return tuple(dict.fromkeys(a.name for a in statement.operands
                               if a.name in prior and program.updates_in_place(a.name)))


def group_counts(
    program: Program, group: Sequence[str], capacity: int, *, budget: int | None = None, solver=None,
) -> tuple[PhaseBound, ...]:
    """Count the phases of a group of statements under every combination of their certified covers, the strongest first.

    A counting phase of the group holds the points of every member. Its work
    cap at a budget is the sum of the members' caps there, each under one of
    its own certified covers (``cover_counts``): an input that two members
    read is charged to each of their caps, while the phase's marks charge it
    once per load. A joint bound would have to cover every allocation of
    the budget, including overlaps between members' address sets. The
    work is the members' total, and every intermediate any member accesses
    is charged artificially, which holds exactly when each is made once. The
    family is every combination of the members' covers; a tie keeps the
    members' optimal covers first. A member without a certified cover leaves
    the group nothing to count it with.

    >>> from deinsum import fusion, mttkrp
    >>> counts = group_counts(fusion(2, 2, 2), ("h", "y"), 6)
    >>> [(count.value, count.term, count.budget) for count in counts]  # The floor masks four different cover choices.
    [(14, -1, 9), (14, -3, 7), (14, -3, 7), (14, -4, 7)]
    >>> group_counts(mttkrp(8, 8, 8, 8), ("x", "u"), 8)[0].value < 2498  # The consumer alone counts more.
    True
    """
    members = tuple(program.statement(name) for name in group)
    if any(_post_update_reads(program, statement) for statement in members):
        return ()  # Earlier mutable writes are not covered by the fresh-root accounting.
    families = [cover_family(program.incidence(statement.output.name), solver=solver) for statement in members]
    if not all(families):
        return ()
    _, artificial, scope = _marked(program, (access for statement in members for access in statement.accesses))
    work = sum(program.work_of(statement.output.name) for statement in members)
    counts = []
    for chosen in product(*families):
        caps = tuple(cover.cap(statement.accesses) for cover, statement in zip(chosen, members, strict=True))
        counts.append(phase_bound(capacity, work, caps, artificial=artificial, floor=program.compulsory, budget=budget, scope=scope,
                                  cover=chosen[0] if len(chosen) == 1 else None, covers=chosen if len(chosen) > 1 else (),
                                  classes=tuple((statement.accesses, cover, ()) for cover, statement in zip(chosen, members, strict=True))))
    return tuple(sorted(counts, key=lambda count: -count.term))


def phase_bounds(
    program: Program, statement: str, capacity: int, *, budget: int | None = None, solver=None,
) -> tuple[PhaseBound, ...]:
    """Lower-bound traffic for one statement at one capacity, each bound with the traces it covers.

    Any trace is cut into counting phases of ``X - S`` marks, where a mark is
    a load or the first creation of an output word of ``statement``. The
    declaration decides which counts exist. Without a ``budget`` each is
    taken at its strongest integer budget; with one, all are taken there, to
    compare the counts before changing the budget.

    - The certified covers of the statement's accesses bound the work of a
      phase (``cover_counts``); the strongest is kept. This counts every
      creation of a projected intermediate, so under permission it covers
      only a trace that makes each one once.
    - For a final output reading a reduction-free product of two inputs and one
      direct input, map the factors through the product's ordered dimensions
      into the consumer's coordinates. Each supply class evaluates the
      documented family of certified covers of its own roles and the weights are
      summed by tensor, so only the union of a tensor's addresses is charged:
      the direct input, the mapped factors and the output bound the updates
      using products made in this phase, and the consumer's own three
      projections the updates using products made earlier. The mixed count is
      the strongest term over the combinations, a tie keeping the least
      covers, and covers every legal trace. The mandatory output store pays
      for a first creation; this argument gives no extra count for an
      intermediate destination or for roles no cover admits.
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
    if type(capacity) is not int or capacity < 3:
        raise ValueError("the three distinct words require capacity of at least three")
    counts = cover_counts(program, statement, capacity, budget=budget, solver=solver)
    if not counts:
        consumer = program.statement(statement)
        uncovered = "".join(axis for axis in program.axes[statement]
                            if all(axis not in access.axes for access in consumer.accesses))
        raise ValueError(f"statement does not admit a cover: no access of {statement} depends on axis {uncovered!r}")
    return (counts[0], *supply_counts(program, statement, counts, capacity, budget=budget, solver=solver))


def supply_counts(
    program: Program, statement: str, counts: Sequence[PhaseBound], capacity: int, *, budget: int | None = None, solver=None,
) -> tuple[PhaseBound, ...]:
    """Count the phases of a consumer's two supply classes, the mixed count then the phase-local count, or nothing.

    The first bullet of ``phase_bounds`` gives the statement's counts
    (``counts``), whose covers cap the class of updates using a product made
    in an earlier phase. A consumer that reads one reduction-free product of
    two inputs beside one direct input and writes a final output also has its
    updates using a product made in the phase bounded through the product's
    factors (``_supply_classes``); each class evaluates the documented family
    of certified covers of its roles, and the strongest term is kept. The
    mixed count covers every legal trace under every rule, since no mark is a
    product's creation; the phase-local count carries its premise as its
    scope.

    >>> from deinsum import mttkrp
    >>> counts = cover_counts(mttkrp(8, 8, 8, 8), "u", 8)
    >>> [(b.value, b.artificial) for b in supply_counts(mttkrp(8, 8, 8, 8), "u", counts, 8)]
    [(1551, 0), (3212, 0)]
    """
    consumer = program.statement(statement)
    classes = _supply_classes(program, consumer)
    if classes is None:
        return ()
    product, roles, correspondence = classes
    # Per class and per cover of its family: the cap over the roles, and what the count lists for it.
    local = [(cover.cap(roles), (roles, cover, correspondence)) for cover in _role_covers(program, statement, roles, solver)]
    # The compute-once terms rank the consumer's covers for a different
    # sum of caps. Restore proposer-first order for ties in the mixed count.
    covers = sorted((count.cover for count in counts if count.cover is not None), key=lambda cover: not cover.optimal)
    incoming = [(cover.cap(consumer.accesses), (consumer.accesses, cover, ())) for cover in covers]
    if not local or not incoming:
        return ()
    work = program.work_of(statement)
    mixed = [phase_bound(capacity, work, (near[0], far[0]), budget=budget, floor=program.compulsory, scope=EVERY_TRACE,
                         classes=(near[1], far[1])) for near in local for far in incoming]
    conditional = max((phase_bound(capacity, work, (near[0],), budget=budget, floor=program.compulsory, classes=(near[1],))
                       for near in local), key=lambda count: count.term)
    # A tie keeps the family's least covers, which come first.
    return max(mixed, key=lambda count: count.term), replace(conditional, scope=Scope(phase_local=PhaseLocal(product, conditional.budget)))


def _supply_classes(
    program: Program, consumer: Statement,
) -> tuple[str, tuple[Access, ...], tuple[tuple[str, str], ...]] | None:
    """Find the product a consumer reads and map into its coordinates the accesses charged to a product made in its phase.

    Return the product's name; the roles charged to an update whose product
    was made in the consumer's counting phase, its direct input, the two
    factors mapped through the producer's dimensions and its output; and
    the correspondence, each dimension of the producer's output paired with
    the axis of the consumer's read that selects it. An update whose product
    was made earlier charges the consumer's own accesses, which need no
    mapping. ``None`` comes back without the structure the counts need: a
    statement of other than two operands; an array a statement updates in
    place, which is no product, since its reader reads the array's input
    value, not anything the statement made; or a producer that is not a
    product of two inputs.
    """
    if (len(consumer.operands) != 2 or consumer.bounds or
            any(a.has_offsets for a in consumer.accesses) or
            program.updates_in_place(consumer.output.name) or
            program.same_statement_reads(consumer.output.name) or
            _post_update_reads(program, consumer)):
        return None
    read = [access for access in consumer.operands if access.name in program.statements]
    if len(read) != 1 or consumer.output.name not in program.outputs:
        return None
    product = read[0]
    maker = program.statements[product.name]
    if len(maker.operands) != 2:
        return None
    factors = maker.operands
    direct = consumer.operands[1] if product == consumer.operands[0] else consumer.operands[0]
    if (program.updates_in_place(product.name) or maker.reduction or maker.bounds or
            any(a.has_offsets for a in maker.accesses) or program.same_statement_reads(product.name) or
            any(factor.name in program.statements for factor in factors)):
        return None

    # Dimension h of the read selects dimension h of the producer's output,
    # even when the two statements use different axis names or permutations.
    correspondence = tuple(zip(maker.output.axes, product.axes, strict=True))
    mapped = tuple(Access(factor.name, "".join(dict(correspondence)[a] for a in factor.axes)) for factor in factors)
    return product.name, (direct, *mapped, consumer.output), correspondence


def _role_covers(program: Program, statement: str, roles: Sequence[Access], solver) -> tuple[Cover, ...]:
    """List the certified covers of the roles' documented family over the statement's axes, the least cover first."""
    axes = program.axes[statement]
    return cover_family(tuple(tuple(int(axis in access.axes) for axis in axes) for access in roles), solver=solver)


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
    For any cover, distinct arrays or not, use ``cover_counts``.

    >>> from deinsum import gemm, mttkrp
    >>> three_projection_bound(gemm(8, 8, 8), "C", 8)
    368
    >>> three_projection_bound(mttkrp(8, 8, 8, 8), "u", 8, budget=20)
    2368
    """
    consumer = _three_projection_statement(program, statement, capacity)
    _, artificial, scope = _marked(program, consumer.accesses)
    work = program.work_of(statement)
    charged = tensor_weights(consumer.accesses, THREE_PROJECTIONS)
    count = phase_bound(capacity, work, (WorkCap.from_weights(weight for _, weight in charged),), artificial=artificial,
                        floor=program.compulsory, budget=3 * capacity if budget is None else budget, scope=scope, charged=charged)
    return count.value


def _three_projection_statement(program: Program, statement: str, capacity: int) -> Statement:
    """Require a consumer whose three distinct half-weight projections cover its domain and fit an update."""
    if type(capacity) is not int or capacity < 3:
        raise ValueError("the three distinct words require capacity of at least three")
    consumer = program.statement(statement)
    if _post_update_reads(program, consumer):
        raise UnsupportedProof("three-projection bound does not account for a read after an in-place update")
    if len({access.name for access in consumer.accesses}) != 3 or uncovered_axes(program.axes[statement], consumer.accesses, THREE_PROJECTIONS):
        raise ValueError("statement does not admit the three distinct half-weight projections")
    return consumer


def phase_local_holds(
    program: Program, statement: str, trace: Iterable[Move | Point], capacity: int, budget: int,
) -> bool:
    """Test whether a trace makes every consumed product in the consumer's counting phase.

    Cut the trace before each ``(budget - capacity + 1)``th mark since phase
    entry, counting from the start of the trace, where a mark is a load or the
    first creation of an output word of ``statement``. The statement must be
    one for which ``phase_bounds`` forms the conditional count: it reads
    exactly one produced tensor, a reduction-free product of two inputs,
    and writes a final output whose supply classes admit covers. Report whether every update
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
    if type(capacity) is not int or capacity < 3:
        raise ValueError("the three distinct words require capacity of at least three")
    consumer = program.statement(statement)
    if type(budget) is not int or budget <= capacity:
        raise ValueError("the projection budget must be an integer greater than capacity")
    classes = _supply_classes(program, consumer)
    if classes is None or not _role_covers(program, statement, classes[1], None):
        raise ValueError(f"{statement} has no phase-local count: it needs exactly one product of two inputs "
                         "with no reduction axes, a final output, and roles a cover admits")
    product = classes[0]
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

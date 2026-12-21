"""Analyze a declared program at one capacity and offer a replayable candidate.

>>> from deinsum import Access, Statement, Program, replay
>>> weighted = Program({"i": 2, "k": 3}, (
...     Statement(Access("A", "ik"), Access("v", "k"), Access("h", "i"), "k"),
...     Statement(Access("h", "i"), Access("w", "i"), Access("score", ""), "i")), ("score",))
>>> report = analyze_io(weighted, capacity=5, recomputation={"h": True})
>>> report.lower_bound, report.certificate.compulsory, report.certificate.claimed
(12, 12, 'compulsory floor')
>>> chosen = report.candidate()
>>> chosen.strategy, chosen.order.label, chosen.counted.traffic, chosen.counted.peak
('reuse', 'h in boxes of i by 2', 16, 4)
>>> replay(weighted, {"A": [[1, 2, 3], [4, 0, 1]], "v": [2, -1, 1], "w": [-1, 2]}, 5,
...        report.candidate_trace(), recomputation=report.recomputation).outputs
{'score': 15}
"""

from collections import Counter
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from fractions import Fraction
from math import floor, prod

from .bounds import EVERY_TRACE, PhaseBound, group_counts, phase_bound
from .covers import Cover, optimal_cover, rational_power, tile_constants
from .graphs import SymbolicGraph, candidate_groups, symbolic_graph
from .model import Access, Move, Point, Program, Statement, Word
from .replay import Replay, Rule, describe_rule, resolve_rule
from .schedules import STRATEGIES, BoxOrder, StatementOrder, candidate_orders, least_cost, replay_candidates
from .schedules import Order

# The branches upstream's ``SoapStatement.solve`` returns through, named as its recorder names them.
NO_FREE_SYMBOLS = "no_free_symbols"
CONSTANT_INTENSITY = "constant_intensity"
FREE_PARAMETER = "free_parameter"
SOLVER = "solver"
# The order every declaration supports, named in every explanation as the fallback it is.
FALLBACK = "Fallback: statement order, store and release, which every declaration supports."
COMBINED = ("Each group's count bounds the whole program for any interleaving, since every legal trace runs that group's points; "
            "counts are combined by maximum, never summed, because the groups overlap.")
TIGHTER_CAP = ("A tighter cap would share that budget between the members, at the price of a share per member fixed in advance, "
               "which no control needs.")


@dataclass(frozen=True)
class GroupCertificate:
    """Certify one group's phase counts: its statements, work, the intermediates charged artificially, their scope and a count per combination of covers.

    A group of one statement has a count under each of its certified covers;
    a group of several has one under each combination of its members'
    covers, whose caps are summed at the one budget. A tighter cap would
    share that budget between the members, at the price of a share per
    member fixed in advance, which no control needs.

    >>> from deinsum import gemm
    >>> proof, = analyze_io(gemm(3, 3, 3), capacity=3).certificate.groups
    >>> (proof.statements, proof.work, proof.marked, [(c.value, c.budget) for c in proof.counts])
    (('C',), 27, (), [(39, 6)])
    """

    statements: tuple[str, ...]
    work: int
    marked: tuple[str, ...]
    artificial: int
    scope: str
    counts: tuple[PhaseBound, ...]


@dataclass(frozen=True)
class Certificate:
    """Certify a reported lower bound: the compulsory floor, each group's counts and the term claimed.

    ``rule`` spells the recomputation rule the counts are read under, the
    strict rule for the compute-once family's certificate, and ``claimed``
    names the term reported: the compulsory floor, or the phase count of one
    group. ``explanation`` names the regime, the groups considered and the
    term claimed, and says why.

    >>> from deinsum import gemm
    >>> report = analyze_io(gemm(3, 3, 3), capacity=3)
    >>> (report.certificate.compulsory, report.certificate.claimed, report.certificate.lower_bound)
    (27, 'phase count of C', 39)
    """

    inputs: tuple[str, ...]
    outputs: tuple[str, ...]
    input_words: int
    output_words: int
    compulsory: int
    rule: str
    lower_bound: int
    claimed: str
    groups: tuple[GroupCertificate, ...]
    explanation: str


@dataclass(frozen=True)
class SoapReference:
    """Identify one group as a pinned upstream record does: expressions, intensity, budget, tile and leading term.

    The fields map one for one onto ``IOAnalysisSubgraph`` of the pinned
    code: the group, its statements and inputs, the variables, the
    required-data and work expressions, the intensity, the tile and the
    leading traffic term ``Q``. All are derived from the declaration; no
    reproduction record is read. ``branch`` names the return upstream takes
    by the same test on exact expressions, ``responder`` the proposer that
    answered a solver exchange, and the irrational quantities are enclosed
    between rationals certified by integer powers. ``count`` is the finite
    certificate at the reference budget, when that budget is an integer.

    A group of several statements has the reference of the fused statement
    upstream would form: its data is the group's external accesses, an
    intermediate produced and read only inside being omitted, and its work is
    the product of all their axes, which counts a product's multiplication
    inside its consumer's step where the declaration executes it as a point
    of its own. It has no finite certificate of its own; the group's counts
    stand beside it, under their members' covers.

    ``required_data`` counts every projection outside the group.
    ``recorded_data`` is the same data as the pinned code states it
    (``_recorded``): what is read at its size and what is written at its
    output size when its statement reduces, then the terms of low degree
    dropped.

    >>> from deinsum import fusion, mttkrp
    >>> [(r.required_data, r.recorded_data) for r in analyze_io(fusion(8, 8, 8), capacity=8).soap_reference]
    [('i*j*k + k + i*j', 'i*j*k + i*j'), ('i*j + j + i', 'i*j + j + i'), ('i*j*k + k + j + i', 'i*j*k')]
    >>> reference = analyze_io(mttkrp(8, 8, 8, 8), capacity=8).soap_reference[0]
    >>> reference.required_data, reference.recorded_data  # x is written without reducing: its own term goes.
    ('j*l + k*l + j*k*l', 'j*l + k*l')
    """

    group: str
    statements: tuple[str, ...]
    inputs: tuple[str, ...]
    variables: tuple[str, ...]
    required_data: str
    recorded_data: str
    work: str
    branch: str
    responder: str | None = None
    intensity: tuple[Fraction, Fraction] | None = None
    budget: Fraction | None = None
    lengths: tuple[Fraction, ...] | None = None
    inner_tile: tuple[tuple[Fraction, Fraction], ...] | None = None
    leading_term: tuple[Fraction, Fraction] | None = None
    count: PhaseBound | None = None


@dataclass(frozen=True)
class Group:
    """Describe one candidate group of statements and the proof counted for it.

    ``covers`` lists the certified covers its counts were taken under, each
    once: the statement's own for a group of one statement, and for several
    every cover of every combination of theirs. ``bound`` is the strongest
    count or ``None`` without a cover. ``tile`` is the integer box nearest
    the reference tile of a group of one statement; a group of several
    proposes none.

    >>> from deinsum import gemm
    >>> (group,) = analyze_io(gemm(3, 3, 3), capacity=3).groups
    >>> group.statements, [access.name for access in group.projections], group.tile
    (('C',), ['A', 'B', 'C'], BoxOrder(statement='C', sides={'i': 1, 'j': 1}, supply=None, hold={}, within_step=None, lines={}))
    >>> group.bound.value, [cover.proposer for cover in group.covers]
    (39, ['vertex enumeration'])
    """

    statements: tuple[str, ...]
    projections: tuple[Access, ...]
    explanation: str
    covers: tuple[Cover, ...]
    bound: PhaseBound | None
    tile: BoxOrder | None = None  # The integer box nearest the continuous reference; the selected candidate may differ.


@dataclass(frozen=True)
class Strategy:
    """Describe one named family of candidate orders with the bound that covers their traces.

    The ``reuse`` family makes each intermediate once, so its certificate is
    read under the strict rule and its ``hypotheses`` say what carries that
    bound to the report's rule. The ``recompute`` family's certificate is the
    report's own, read under the report's rule and covering every trace, so
    it needs no hypothesis.

    >>> from deinsum import fusion, mttkrp
    >>> (reuse,) = analyze_io(fusion(2, 3, 5), capacity=4, recomputation=False).strategies
    >>> reuse.name, reuse.lower_bound, reuse.hypotheses
    ('reuse', 40, ())
    >>> [order.label for order in reuse.orders][:2]
    ['statement order, store and release', 'statement order, retain intermediates']
    >>> reuse, again = analyze_io(mttkrp(8, 8, 8, 8), capacity=8).strategies
    >>> (reuse.lower_bound, dict(reuse.certificate.rule), reuse.hypotheses)
    (2498, {'x': False}, ("traces of this family make each x once, so the strict rule's counts cover them under the report's rule",))
    >>> again.lower_bound, dict(again.certificate.rule), again.hypotheses
    (704, {'x': True}, ())
    """

    name: str
    orders: tuple[Order, ...]
    lower_bound: int
    hypotheses: tuple[str, ...]
    certificate: Certificate


@dataclass(frozen=True)
class Candidate:
    """Report one selected candidate: its strategy, its order and the replay without values that counted it.

    The selection is the best order in the supplied family by traffic, then
    peak, then executed updates, then the family's order; it is not a proof
    that no cheaper legal trace exists.

    >>> from deinsum import fusion
    >>> chosen = analyze_io(fusion(1, 1, 1), capacity=3).candidate()
    >>> chosen.strategy, chosen.order.label, chosen.counted.traffic, chosen.counted.outputs
    ('reuse', 'statement order, retain intermediates', 4, None)
    """

    strategy: str
    order: Order
    counted: Replay


@dataclass(frozen=True)
class Miss:
    """Report one generated order that exceeded the capacity, with the words resident at its peak.

    A report returns a ``NoFit`` of these when none of its orders fits,
    which does not prove the program infeasible: only an update whose own
    distinct words exceed the capacity does. A box of side one fits
    whenever one of its statement's updates fits, and a statement with
    several free axes runs in lines before the boxes (``BoxOrder.lines``),
    but every other statement of the order runs as one group, so a report
    reaches this outcome when such a group needs more words than the
    capacity: in RI-TJ, V has one free axis and as one group holds every
    D word until its last use.

    >>> from deinsum import gemm, replay, schedule_in_statement_order
    >>> p = gemm(2, 2, 2)
    >>> trace = schedule_in_statement_order(p, release_between_statements=True)
    >>> miss = Miss(StatementOrder(release=True), replay(p, None, p.total_words, trace))
    >>> miss.order.label, miss.counted.peak, miss.counted.peak_at
    ('statement order, store and release', 6, Point(statement='C', indices=(0, 1, 0)))
    >>> len(miss.counted.resident_at_peak)
    6
    """

    order: Order
    counted: Replay


@dataclass(frozen=True)
class NoFit:
    """Report that no generated order fits the capacity, which does not prove the program infeasible.

    >>> from deinsum import mttkrp
    >>> analyze_io(mttkrp(8, 2, 2, 2), capacity=4, recomputation=False).candidate().order.label  # x in lines of j fits four words.
    'u in boxes of i by 1, l by 2, x made in lines of j'
    >>> from deinsum import Access, Program, Statement
    >>> ritj = Program({"p": 8, "i": 8, "j": 8}, [
    ...     Statement(Access("E", "pij"), Access("D", "ij"), Access("V", "p"), "ij"),
    ...     Statement(Access("E", "pij"), Access("V", "p"), Access("J", "ij"), "p")], ("J",))
    >>> outcome = analyze_io(ritj, capacity=4, recomputation=False).candidate()  # V has one free axis, so it has no line.
    >>> isinstance(outcome, NoFit), len(outcome.misses)
    (True, 22)
    >>> [(miss.order.label, miss.counted.peak) for miss in outcome.misses[:3]]
    [('statement order, store and release', 66), ('statement order, retain intermediates', 521), ('V in boxes of p by 1', 66)]
    """

    misses: tuple[Miss, ...]


@dataclass(frozen=True)
class Infeasible:
    """Report a prescribed update whose distinct words cannot all be resident at the capacity.

    >>> from deinsum import Access, Program, Statement
    >>> square = Statement(Access("A", "ik"), Access("A", "kj"), Access("C", "ij"), "k")
    >>> outcome = analyze_io(Program(dict(i=2, j=2, k=2), [square], ("C",)), capacity=2).candidate()
    >>> isinstance(outcome, Infeasible), outcome.point
    (True, Point(statement='C', indices=(0, 0, 1)))
    >>> outcome.words
    (Word(array='A', indices=(0, 1)), Word(array='A', indices=(1, 0)), Word(array='C', indices=(0, 0)))
    """

    point: Point
    words: tuple[Word, ...]


Outcome = Candidate | NoFit | Infeasible


@dataclass(frozen=True)
class Report:
    """Bind a declaration, a capacity and one snapshot of the rule; bound traffic without enumerating and offer candidates on request.

    ``lower_bound`` is the compulsory floor or the strongest phase count that
    holds for every trace the rule permits, whichever is larger;
    ``certificate`` names the term claimed, and ``groups`` explain each
    candidate group's counts, the certified covers they used and the
    continuous ``soap_reference`` derived from the declaration, one per
    group in the same order. ``fallback`` is the fallback order's own
    replay. ``candidate`` counts each
    strategy's generated orders without values once and keeps the selection
    of each request; ``candidate_trace`` then makes a fresh trace of the
    selection for an independent numerical replay under ``recomputation``.

    >>> from deinsum import Access, Statement, Program, replay
    >>> weighted = Program({"i": 2, "k": 3}, (
    ...     Statement(Access("A", "ik"), Access("v", "k"), Access("h", "i"), "k"),
    ...     Statement(Access("h", "i"), Access("w", "i"), Access("score", ""), "i")), ("score",))
    >>> report = analyze_io(weighted, capacity=5, recomputation={"h": True})
    >>> report.lower_bound, report.recomputation
    (12, mappingproxy({'h': True}))
    >>> chosen = report.candidate()
    >>> chosen.strategy, chosen.order.label, chosen.counted.traffic, chosen.counted.peak
    ('reuse', 'h in boxes of i by 2', 16, 4)
    >>> replay(weighted, {"A": [[1, 2, 3], [4, 0, 1]], "v": [2, -1, 1], "w": [-1, 2]}, 5,
    ...        report.candidate_trace(), recomputation=report.recomputation).outputs
    {'score': 15}
    """

    program: Program
    capacity: int
    recomputation: Mapping[str, bool]
    lower_bound: int
    groups: tuple[Group, ...]
    strategies: tuple[Strategy, ...]
    soap_reference: tuple[SoapReference, ...]
    certificate: Certificate
    _impossible: Infeasible | None = field(repr=False, compare=False)
    _counts: dict[str, list[tuple[Order, Replay]]] = field(default_factory=dict, repr=False, compare=False)
    _selections: dict[str | None, Outcome] = field(default_factory=dict, repr=False, compare=False)

    def candidate(self, strategy: str | None = None) -> Outcome:
        """Select the least-cost fitting candidate of one strategy or of all, counting each strategy's orders once."""
        if strategy not in self._selections:
            self._selections[strategy] = self._select(*_offered(self.strategies, strategy))
        return self._selections[strategy]

    @property
    def fallback(self) -> Candidate | Miss:
        """Count the fallback at this capacity: statement order with release between statements, a Candidate if it fits, else its Miss.

        Its moves do not depend on the rule and it is counted under the strict
        rule, which it satisfies; compare it with ``candidate()`` at the same
        capacity.

        >>> from deinsum import fusion, gemm
        >>> report = analyze_io(fusion(2, 2, 2), capacity=6)
        >>> report.fallback.order.label, report.fallback.counted.traffic, report.candidate().counted.traffic
        ('statement order, store and release', 22, 14)
        >>> analyze_io(gemm(8, 8, 8), capacity=8).fallback.counted.peak  # A Miss: a row of C stays resident with its operands.
        73
        """
        order, run = self._counts_of("reuse")[0]
        return Candidate("reuse", order, run) if run.peak <= self.capacity else Miss(order, run)

    def candidate_trace(self, strategy: str | None = None) -> Iterator[Move | Point]:
        """Make a fresh trace of the selected candidate, or raise ValueError naming the words that prevent one."""
        chosen = self.candidate(strategy)
        if not isinstance(chosen, Candidate):
            raise ValueError(f"no candidate trace at {self.capacity} words: {_describe(chosen)}")
        return chosen.order.trace(self.program)

    def _select(self, strategy: str | None, names: tuple[str, ...]) -> Outcome:
        """Return the proved-infeasible update, else the least-cost fitting order or the misses, from counts kept per strategy."""
        if self._impossible is not None:
            return self._impossible
        measured = [((name, order), run) for name in names for order, run in self._counts_of(name)]
        best = least_cost(((key, run) for key, run in measured if run.peak <= self.capacity))
        if best is None:
            return NoFit(tuple(Miss(order, run) for (_, order), run in measured))
        (name, order), run = best
        return Candidate(name, order, run)

    def _counts_of(self, strategy: str) -> list[tuple[Order, Replay]]:
        """Count a strategy's orders without values under its rule, once, each replayed to the end so its peak is known."""
        if strategy not in self._counts:
            rule = False if strategy == "reuse" else self.recomputation
            traces = ((order, order.trace(self.program)) for order in candidate_orders(self.program, strategy, _tiles(self.groups)))
            self._counts[strategy] = replay_candidates(self.program, None, self.program.total_words, traces, recomputation=rule)
        return self._counts[strategy]


def analyze_io(program: Program, capacity: int, *, recomputation: Rule = True, solver=None) -> Report:
    """Bind a declaration, a capacity and one snapshot of the rule, then bound traffic and offer candidates on request.

    Every candidate group, each statement alone and each connected set of
    statements (``candidate_groups``), is asked the same question, how much
    traffic every schedule must pay at this capacity: the compulsory floor
    or the capacity term of a phase count under the group's certified covers,
    whichever is larger, with the term claimed named. The covers come from
    the incidence of the accesses through the cover proposer ``solver``,
    admitted only by the exact check; the default proposer enumerates
    vertices exactly. The symbolic parts read the declaration alone: no
    point, trace or numerical input is enumerated before a candidate is
    requested, and the fallback is statement order with release between
    statements.

    >>> from deinsum import Access, Statement, Program, gemm
    >>> weighted = Program({"i": 2, "k": 3}, (
    ...     Statement(Access("A", "ik"), Access("v", "k"), Access("h", "i"), "k"),
    ...     Statement(Access("h", "i"), Access("w", "i"), Access("score", ""), "i")), ("score",))
    >>> report = analyze_io(weighted, capacity=5)
    >>> report.lower_bound, report.certificate.claimed, [g.statements for g in report.groups]
    (12, 'compulsory floor', [('h',), ('score',), ('h', 'score')])
    >>> report = analyze_io(gemm(3, 3, 3), capacity=3)
    >>> report.lower_bound, report.certificate.claimed, [g.tile for g in report.groups]
    (39, 'phase count of C', [BoxOrder(statement='C', sides={'i': 1, 'j': 1}, supply=None, hold={}, within_step=None, lines={})])
    """
    if type(capacity) is not int or capacity < 0:
        raise ValueError("capacity must be a nonnegative number of scalar words")
    permitted = resolve_rule(program, recomputation)
    rule = describe_rule(program, permitted)
    graph = symbolic_graph(program)
    analyzed = tuple(_analyze_group(program, group, capacity, solver, permitted, graph) for group in candidate_groups(program))
    every = _certificate(program, rule, analyzed, lambda entry: entry.every_trace)
    # The compute-once family is counted under the strict rule, which its traces satisfy by making each marked intermediate
    # once; its premises carry that bound to the report's rule. The permitted family's certificate is the report's own.
    reuse = _certificate(program, describe_rule(program, frozenset()), analyzed, lambda statement: True)
    certificates = {"reuse": (reuse.lower_bound, _premises(analyzed), reuse), "recompute": (every.lower_bound, (), every)}
    names = tuple(name for name in STRATEGIES if name != "recompute" or permitted)
    tiles = _tiles(entry.group for entry in analyzed)
    strategies = tuple(Strategy(name, candidate_orders(program, name, tiles), *certificates[name]) for name in names)
    return Report(program, capacity, rule, every.lower_bound, tuple(entry.group for entry in analyzed), strategies,
                  tuple(entry.reference for entry in analyzed), every, _infeasible(program, capacity))


@dataclass(frozen=True)
class _Analyzed:
    """Hold what one candidate group contributes to a report, and whether its strongest count covers every trace under the rule."""

    group: Group
    certificate: GroupCertificate
    reference: SoapReference
    every_trace: bool

    @property
    def strongest(self) -> PhaseBound | None:
        """Return the group's strongest count, or None when it has none."""
        return self.certificate.counts[0] if self.certificate.counts else None


def _analyze_group(
    program: Program, group: tuple[str, ...], capacity: int, solver, permitted: frozenset[str], graph: SymbolicGraph,
) -> _Analyzed:
    """Count one candidate group's phases under its certified covers and derive its continuous reference."""
    statements = tuple(program.statement(name) for name in group)
    counts = group_counts(program, group, capacity, solver=solver)
    marked = tuple(dict.fromkeys(access.name for statement in statements for access in statement.accesses if access.name in program.intermediates))
    strongest = counts[0] if counts else None
    certificate = GroupCertificate(group, sum(program.work_of(statement.output.name) for statement in statements), marked,
                                   strongest.artificial if strongest else 0, strongest.scope if strongest else EVERY_TRACE, counts)
    reference = _reference(program, group, capacity, counts, graph, solver)
    covers = tuple(dict.fromkeys(cover for count in counts for cover in (count.covers or (count.cover,))))
    described = Group(group, tuple(access for statement in statements for access in statement.accesses),
                      _explain(program, certificate, reference, graph), covers, strongest,
                      _tile_order(program, group[0], reference) if len(group) == 1 else None)
    return _Analyzed(described, certificate, reference, not any(tensor in permitted for tensor in marked))


def _tile_order(program: Program, name: str, reference: SoapReference) -> BoxOrder | None:
    """Propose the integer box nearest the continuous reference: each tile length floored and clipped, on a statement with a reduction.

    >>> from deinsum import gemm
    >>> _tile_order(gemm(8, 8, 8), "C", analyze_io(gemm(8, 8, 8), capacity=8).soap_reference[0])
    BoxOrder(statement='C', sides={'i': 2, 'j': 2}, supply=None, hold={}, within_step=None, lines={})
    """
    if reference.branch != SOLVER or reference.inner_tile is None or not program.statement(name).reduction:
        return None
    free = list(program.free_axes(name))
    if not free:  # Every length of the tile streams in the reduction's order, so there is nothing to cut.
        return None
    # Each length is the floor of its enclosure's upper end, at least one and at most the extent.
    return BoxOrder(name, {axis: max(1, min(program.extents[axis], floor(reference.inner_tile[program.axes[name].index(axis)][1])))
                           for axis in free})


def _tiles(groups: Iterable[Group]) -> dict[str, BoxOrder]:
    """Map each statement to the box nearest its reference tile, for those with one."""
    return {group.tile.statement: group.tile for group in groups if group.tile is not None}


def _premises(analyzed: tuple[_Analyzed, ...]) -> tuple[str, ...]:
    """State, once per intermediate, the premise each compute-once count needs from a trace outside the strict rule."""
    marked = tuple(dict.fromkeys(entry.certificate.marked for entry in analyzed
                                 if entry.certificate.marked and not entry.every_trace))
    return tuple(f"traces of this family make each {', '.join(tensors)} once, so the strict rule's counts cover them under "
                 "the report's rule" for tensors in marked)


def _certificate(program: Program, rule: str, analyzed: tuple[_Analyzed, ...], covers) -> Certificate:
    """Combine the compulsory floor with the strongest count of each group whose scope ``covers`` accepts, by maximum."""
    compulsory = program.compulsory
    read = sum(program.tensors[name].size for name in program.inputs)
    stored = sum(program.tensors[name].size for name in program.outputs)
    floor_text = (f"every legal trace reads each word of {_joined(program.inputs)} once and stores each word of "
                  f"{_joined(program.outputs)} once: {compulsory} transfers")
    considered = f"Groups considered: {_names(tuple(entry.certificate.statements for entry in analyzed))}."
    counted = [entry for entry in analyzed if entry.strongest is not None and covers(entry)]
    best = max(counted, key=lambda entry: entry.strongest.value, default=None)
    groups = tuple(entry.certificate for entry in analyzed)
    if best is None or best.strongest.value <= compulsory:
        top = max(counted, key=lambda entry: entry.strongest.term, default=None)
        largest = "" if top is None or top.strongest.term <= 0 else (
            f"; the largest capacity term is {top.strongest.term} transfers at X={top.strongest.budget}, "
            f"counted for {_name(top.certificate.statements)}")
        explanation = (f"Compulsory traffic claimed; regime: compulsory traffic at this capacity, which every legal trace pays. "
                       f"{floor_text[0].upper()}{floor_text[1:]}. No phase count above it holds for every trace under this rule"
                       f"{largest}. {COMBINED} {considered} {FALLBACK}")
        return Certificate(program.inputs, program.outputs, read, stored, compulsory, rule, compulsory, "compulsory floor", groups, explanation)
    claimed = f"phase count of {_name(best.certificate.statements)}"
    explanation = (f"Capacity term claimed; regime: capacity-limited at this capacity, where a phase count exceeds the compulsory "
                   f"traffic. The {claimed} gives {best.strongest.value} transfers, above the compulsory floor: "
                   f"{floor_text}. {COMBINED} {considered} {FALLBACK}")
    return Certificate(program.inputs, program.outputs, read, stored, compulsory, rule, best.strongest.value, claimed, groups, explanation)


def _reference(
    program: Program, group: tuple[str, ...], capacity: int, counts: tuple[PhaseBound, ...], graph: SymbolicGraph, solver,
) -> SoapReference:
    """Derive the continuous reference of one group, naming the branch by the same test as upstream.

    A group of one statement is read through the optimal cover of its own
    accesses, the one its counts were taken under. A group of several is read
    as the fused statement upstream forms: a cover over its external
    accesses, what the group produces and reads inside being omitted and a
    shared tensor charged once by the sum of its weights, and a work that is
    the product of all the axes.
    """
    statements = tuple(program.statement(name) for name in group)
    inside = _internal(program, group, graph)
    accesses = tuple(access for statement in statements for access in statement.accesses if access.name not in inside)
    if len(group) > 1:  # The fused statement reads each array once, however many of its members read it.
        accesses = tuple(Access(name, axes) for name, axes in dict.fromkeys((access.name, access.axes) for access in accesses))
    variables = tuple(axis for axis in program.extents if any(axis in program.axes[statement.output.name] for statement in statements))
    inputs = tuple(dict.fromkeys(access.name for access in accesses if access.name in program.inputs))
    data = " + ".join("*".join(access.axes) or "1" for access in accesses) or "1"
    reference = SoapReference(group=";".join(group), statements=group, inputs=inputs, variables=variables, required_data=data,
                              recorded_data=_recorded(statements, inside), work="*".join(variables) or "1", branch=NO_FREE_SYMBOLS)
    if not variables:
        return reference
    if len(group) == 1:
        optimal = next((count.cover for count in counts if count.cover.optimal), None)
        work = program.work_of(group[0])
    else:
        incidence = tuple(tuple(int(axis in access.axes) for axis in variables) for access in accesses)
        optimal = optimal_cover(incidence, solver=solver)
        work = prod(program.extents[axis] for axis in variables)
    if optimal is None:
        return replace(reference, branch=FREE_PARAMETER)
    cap = optimal.cap(accesses)
    low, high = cap.intensity(capacity)
    leading = (Fraction(work) / high, Fraction(work) / low)
    if optimal.exponent == 1:
        return replace(reference, branch=CONSTANT_INTENSITY, intensity=(low, high), leading_term=leading)
    budget = cap.continuous_budget(capacity)
    at_budget = None
    if len(group) == 1 and budget.denominator == 1:
        strongest = next(count for count in counts if count.cover == optimal)
        at_budget = phase_bound(capacity, work, (cap,), artificial=strongest.artificial, floor=strongest.compulsory, budget=int(budget),
                                scope=strongest.scope, charged=strongest.charged, cover=optimal)
    return replace(reference, branch=SOLVER, responder=optimal.proposer, intensity=(low, high), budget=budget,
                   lengths=optimal.lengths, inner_tile=_tile(optimal, budget, len(variables)), leading_term=leading, count=at_budget)


def _recorded(statements: Sequence[Statement], internal: Sequence[str]) -> str:
    """Simplify a group's data as the pinned code does: what is read at its size, what is written at its output size when its statement reduces, then the terms of low degree dropped.

    The pinned code sums the data over a statement's input edges, the
    accumulate edge of a written array among them
    (``calculate_dominator_size``): every read access counts once at its
    size, a tensor two statements read at the same access included, and a
    written array counts at its output size exactly when its statement
    reduces, since only then does it have an accumulate edge; the output of
    a reduction-free statement counts for nothing, and an unread reducing
    output still counts. An intermediate only the group reads counts in
    neither role. What remains keeps its terms within one degree of the
    leading term under lexicographic order in the axis names, that degree
    capped at three (``simplify_dom_size``), with like terms added. The
    package orders the axis names alphabetically where the pinned code takes
    SymPy's generator order, which is not always alphabetical; on every
    recorded expression both pick a leading term of the same degree. No
    record covers a final output that a later statement of its group also
    reads, which this rule counts twice, once as read and once as written.

    >>> from deinsum import mttkrp
    >>> program = mttkrp(2, 2, 2, 2)
    >>> [_recorded((program.statements[name],), ()) for name in ("x", "u")]  # x is written without reducing: it is not counted.
    ['j*l + k*l', 'i*j*k + j*k*l + i*l']
    """
    counted: dict[tuple[str, ...], list] = {}  # Each product of axes: its spelling at first count, then its count.
    seen = set()
    for statement in statements:
        for access in (statement.left, statement.right):
            if access.name not in internal and (access.name, access.axes) not in seen:
                seen.add((access.name, access.axes))
                _count(counted, access.axes)
        if statement.reduction and statement.output.name not in internal:
            _count(counted, statement.output.axes)
    if not counted:
        return "0"
    axes = sorted({axis for key in counted for axis in key})
    leading = max(counted, key=lambda key: tuple(int(axis in key) for axis in axes))
    top = min(len(leading), 3)
    return " + ".join((f"{count}*" if count > 1 else "") + spelling
                      for key, [spelling, count] in counted.items() if len(key) >= top - 1)


def _count(counted: dict[tuple[str, ...], list], axes: str) -> None:
    """Add one count to a product of axes, spelled as first written."""
    key = tuple(sorted(axes))
    if key not in counted:
        counted[key] = ["*".join(axes) or "1", 0]
    counted[key][1] += 1


def _products(expression: str) -> Counter:
    """Count the products of a data expression by their axes, a leading coefficient being a repeat."""
    products = Counter()
    for term in expression.split(" + "):
        pieces = term.split("*")
        products[tuple(sorted("".join(piece for piece in pieces if not piece.isdigit())))] += int(pieces[0]) if pieces[0].isdigit() else 1
    return products


def _tile(cover: Cover, budget: Fraction, axes: int) -> tuple[tuple[Fraction, Fraction], ...] | None:
    """Enclose each tile length at a budget: ``gamma_a * X**e_a`` from the cover's constants and its dual exponents."""
    constants = tile_constants(cover)
    if constants is None:
        return None
    tile = []
    for a in range(axes):
        factors = [rational_power(Fraction(prime), exponent) for prime, exponent in constants[a].items()]
        factors.append(rational_power(budget, cover.lengths[a]))
        tile.append((prod((low for low, _ in factors), start=Fraction(1)), prod((high for _, high in factors), start=Fraction(1))))
    return tuple(tile)


def _offered(strategies: tuple[Strategy, ...], strategy: str | None) -> tuple[str | None, tuple[str, ...]]:
    """Name the strategies a request covers, refusing one the report does not offer."""
    names = tuple(s.name for s in strategies)
    if strategy is not None and strategy not in names:
        raise ValueError(f"unknown strategy {strategy!r}; this report offers {names}")
    return strategy, names if strategy is None else (strategy,)


def _infeasible(program: Program, capacity: int) -> Infeasible | None:
    """Find a prescribed update whose distinct words exceed the capacity, from the declaration alone."""
    for name in program.statements:
        point, words = program.widest_update(name)
        if len(words) > capacity:
            return Infeasible(point, words)
    return None


def _describe(outcome: NoFit | Infeasible) -> str:
    """Name the words that prevent a candidate trace."""
    if isinstance(outcome, Infeasible):
        return f"the update {_show(outcome.point)} needs {', '.join(map(_show, outcome.words))}: {len(outcome.words)} words"
    return "no generated order fits: " + "; ".join(
        f"{miss.order.label} peaks at {miss.counted.peak} words with "
        f"{', '.join(map(_show, miss.counted.resident_at_peak))} resident" for miss in outcome.misses)


def _show(word: Word | Point) -> str:
    """Write an address or an update as ``A[0,1]`` or ``C[0,1,0]``."""
    name, indices = (word.array, word.indices) if isinstance(word, Word) else (word.statement, word.indices)
    return f"{name}[{','.join(map(str, indices))}]"


def _sizes(program: Program, names: Iterable[str]) -> str:
    """List tensors with their word counts, such as ``A 6 words, score 1 word``."""
    return ", ".join(f"{name} {program.tensors[name].size} word{'s' if program.tensors[name].size != 1 else ''}"
                     for name in names)


def _weights(weights: Iterable[Fraction]) -> str:
    """Spell rational weights as ``1/2, 1/2, 1/2``."""
    return ", ".join(str(weight) for weight in weights)


def _approximate(enclosure: tuple[Fraction, Fraction]) -> str:
    """Write an enclosure by its midpoint to three places; the display is approximate, the bounds are exact."""
    return f"{float((enclosure[0] + enclosure[1]) / 2):.3f}"


def _name(group: Sequence[str]) -> str:
    """Name a group as its statements joined by ``with``."""
    return " with ".join(group)


def _joined(items: Sequence[str]) -> str:
    """Join phrases with commas and a final ``and``."""
    return ", ".join(items[:-1]) + f" and {items[-1]}" if len(items) > 1 else items[0]


def _names(groups: Iterable[tuple[str, ...]]) -> str:
    """List groups by name."""
    return _joined([_name(group) for group in groups])


def _projected(program: Program, group: Sequence[str]) -> tuple[str, ...]:
    """List the tensors a group projects, each once, in the order its statements first access them."""
    return tuple(dict.fromkeys(access.name for name in group for access in program.statements[name].accesses))


def _internal(program: Program, group: Sequence[str], graph: SymbolicGraph) -> tuple[str, ...]:
    """List the intermediates a group produces and only it reads: a product with readers, all of them members."""
    members = set(group)
    return tuple(tensor for tensor in program.intermediates if tensor in members and graph.consumers(tensor)
                 and set(graph.consumers(tensor)) <= members)


def _supply(program: Program, group: Sequence[str], tensor: str, graph: SymbolicGraph) -> str:
    """Say where one projected tensor's words come from and go, as seen from inside the group."""
    readers = graph.consumers(tensor)
    here = tuple(reader for reader in readers if reader in group)
    later = tuple(reader for reader in readers if reader not in group)
    output = tensor in program.outputs
    if tensor not in group:
        if output:
            return f"{tensor} is incoming, a final output made outside this group and loaded here"
        return f"{tensor} is incoming, made by {tensor} outside this group and loaded here, charged artificially and made once"
    if here:
        said = f"{tensor} is created by {tensor} and read by {_joined(here)} inside this group"
        said += " and is a final output, stored once" if output else ", charged artificially and made once"
        if later:
            said += f", and by {_joined(later)} later" + ("" if output else ", for whom it is stored or made again under the rule")
        return said
    if later:
        if output:
            return f"{tensor} is created here and read by {_joined(later)} later and is a final output, stored once"
        return f"{tensor} is created here and read by {_joined(later)} later, stored or made again under the rule"
    if output:
        return f"{tensor} is a final output, stored once"
    return f"{tensor} is created here and read by no statement, so no order of the report stores it"


def _supplies(program: Program, group: tuple[str, ...], graph: SymbolicGraph) -> str:
    """Say of each tensor a group projects whether its words are inputs, created inside, incoming, needed later or a final output."""
    projected = _projected(program, group)
    inputs = tuple(tensor for tensor in projected if tensor in program.inputs)
    said = [] if not inputs else [f"{_joined(inputs)} {'are inputs' if len(inputs) > 1 else 'is an input'}, loaded"]
    said += [_supply(program, group, tensor, graph) for tensor in projected if tensor not in inputs]
    return "Projected words: " + "; ".join(said) + "."


def _explain(program: Program, certificate: GroupCertificate, reference: SoapReference, graph: SymbolicGraph) -> str:
    """Explain one group's counts, the certified covers and the reference, with declared names."""
    group = certificate.statements
    floor = program.compulsory
    sizes = (f"Compulsory floor {floor}: read each input once ({_sizes(program, program.inputs)}) and store each final "
             f"output once ({_sizes(program, program.outputs)}).")
    made = "; ".join(f"{tensor} is made by statement {tensor} and read by {', '.join(graph.consumers(tensor)) or 'no statement'}"
                     for tensor in program.intermediates)
    made = (" Intermediates: " + made + ".") if made else ""
    end = f"{_supplies(program, group, graph)} {sizes}{made} {FALLBACK}"
    if not certificate.counts:
        return f"{_uncovered(program, group)}{_reference_text(program, certificate, reference, graph)} {end}"
    return f"{_count_text(program, certificate)}{_reference_text(program, certificate, reference, graph)} {end}"


def _uncovered(program: Program, group: tuple[str, ...]) -> str:
    """Say why a group has no count: no member's accesses give a certified cover over all of its axes."""
    reasons = []
    for member in group:
        axes = program.axes[member]
        uncovered = "".join(axis for axis in axes if all(axis not in access.axes for access in program.statements[member].accesses))
        if uncovered:
            reasons.append(f"{'no access' if len(group) == 1 else f'no access of {member}'} depends on axis {uncovered!r}")
        elif not axes:
            reasons.append(f"{'it' if len(group) == 1 else member} has no axis")
    return (f"Compulsory traffic only for {_name(group)}: {'; '.join(reasons) or 'a member has no certified cover'}, so no cover "
            f"bounds the work of a phase.")


def _count_text(program: Program, certificate: GroupCertificate) -> str:
    """Say how a group's points are counted in phases, under which covers, and whether the count stands above the floor."""
    group = certificate.statements
    floor = program.compulsory
    count = certificate.counts[0]
    if len(group) == 1:
        cover = count.cover
        text = (f"Phase count of {_name(group)}: weights {_weights(cover.weights)} on "
                f"({', '.join(access.name for access in program.statements[group[0]].accesses)}) "
                f"sum by tensor to {', '.join(f'{tensor} {weight}' for tensor, weight in count.charged)}; exponent {cover.exponent}"
                + (", the least, certified by a primal/dual pair" if cover.optimal else "") + f", proposed by {cover.proposer}. ")
    else:
        works = _joined([f"{member} {program.work_of(member)}" for member in group])
        text = (f"Phase count of {_name(group)}: {certificate.work} points, {works}; at X={count.budget} a phase holds at most "
                f"{count.cap} points, {_shares(program, group, count)}, summed; ")
    if count.value > floor:
        text += (f"{count.budget - count.capacity} marks in each of {count.full_phases} full phases"
                 + (f" less {count.artificial} artificial" if count.artificial else "")
                 + f" bound traffic below by {count.value} transfers for {count.scope}, whatever order or grouping a schedule "
                 "uses, since a trace's own marks split these points into phases. "
                 f"This exceeds the compulsory floor {floor}.")
    else:
        text += (f"{'its' if len(group) > 1 else 'Its'} capacity term is at most {count.term} transfers, at X={count.budget}, "
                 + (f"after {count.artificial} artificial charges, " if count.artificial else "")
                 + f"which does not exceed the compulsory floor {floor}; the floor is claimed for every legal trace under this rule.")
    if len(group) > 1:
        text += f" {TIGHTER_CAP}"
        text += "".join(f" {tensor} is read by {'both ' if len(who) == 2 else ''}{_joined(who)}: the phase's marks charge each of "
                        f"its words once, and the sum of caps charges it to each."
                        for tensor, who in _readers(program, group).items() if len(who) > 1)
    for other in certificate.counts[1:]:
        if len(group) == 1:
            text += (f" Also evaluated: weights {_weights(other.cover.weights)}, exponent {other.cover.exponent}, a term of at most "
                     f"{other.term} at X={other.budget}, proposed by {other.cover.proposer}.")
        else:
            proposers = _joined(tuple(dict.fromkeys(cover.proposer for cover in other.covers)))
            text += (f" Also evaluated: {_shares(program, group, other)}, a term of at most {other.term} at X={other.budget}, "
                     f"proposed by {proposers}.")
    return text


def _shares(program: Program, group: tuple[str, ...], count: PhaseBound) -> str:
    """Name each member's share of a phase: its cap at the budget under its cover."""
    return _joined([f"{member} {cover.cap(program.statement(member).accesses).floor(count.budget)} under weights "
                    f"{_weights(cover.weights)} (exponent {cover.exponent})" for member, cover in zip(group, count.covers, strict=True)])


def _readers(program: Program, group: tuple[str, ...]) -> dict[str, tuple[str, ...]]:
    """Map each tensor the members read to the members reading it."""
    read = {member: (program.statements[member].left.name, program.statements[member].right.name) for member in group}
    return {tensor: tuple(member for member in group if tensor in read[member])
            for tensor in dict.fromkeys(tensor for names in read.values() for tensor in names)}


def _reference_text(program: Program, certificate: GroupCertificate, reference: SoapReference, graph: SymbolicGraph) -> str:
    """Say what the continuous reference gives, what the reference of a fused statement leaves out, and what the record simplifies."""
    group = certificate.statements
    fused = ""
    if len(group) > 1:  # The fused statement leaves out what the group produces and reads itself; its tile boxes no member.
        omitted = _internal(program, group, graph)
        leaves = "nothing the group produces" if not omitted else f"{_joined(omitted)}, produced inside the group and read by no statement outside it"
        fused = (f"; this is the reference of the fused statement: its data omits {leaves}, its work is the product of all "
                 "the axes, and no box of a member is derived from its tile")
    if reference.branch == SOLVER:
        tile = "no attaining tile" if reference.inner_tile is None else (
            "tile " + " by ".join(_approximate(length) for length in reference.inner_tile) + f" on ({', '.join(reference.variables)})")
        streamed = program.statements[group[0]].reduction if len(group) == 1 else ""
        uncut = "; no box is derived, the statement having no free axis to cut" if len(group) == 1 and not program.free_axes(group[0]) else ""
        text = (f" Continuous reference: intensity about {_approximate(reference.intensity)} at budget X={reference.budget}, "
                f"{tile}" + (f", of which {streamed} is streamed in its stated order and not cut" if streamed else "")
                + f", a leading term of about {_approximate(reference.leading_term)} transfers{fused}{uncut}")
        if reference.count is not None:
            text += f"; the count at that budget is {reference.count.value}"
        text += "."
    elif reference.branch == CONSTANT_INTENSITY:
        text = (f" Continuous reference: exponent one, so the intensity tends to {_approximate(reference.intensity)} and no "
                f"continuous budget exists{fused}.")
    elif reference.branch == NO_FREE_SYMBOLS:
        text = " Continuous reference: no free symbol, so there is no intensity, budget or tile."
    else:
        text = " Continuous reference: no certified cover of least exponent, so the budget is a free parameter and no tile is derived."
    return text + _data_text(reference)


def _data_text(reference: SoapReference) -> str:
    """Say which projections the data counts and which of them the pinned code's simplification drops."""
    counted = f" Data {reference.required_data} counts every projection outside the group; the pinned code's simplification keeps"
    kept = _products(reference.recorded_data)
    dropped = []
    for term in reference.required_data.split(" + "):
        (key, _), = _products(term).most_common()
        if kept[key]:
            kept[key] -= 1
        else:
            dropped.append(term)
    return counted + (" the same terms." if not dropped else f" {reference.recorded_data}, dropping {_joined(dropped)}.")

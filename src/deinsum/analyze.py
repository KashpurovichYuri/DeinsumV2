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

from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass, field, replace
from fractions import Fraction
from math import floor, prod

from .bounds import EVERY_TRACE, PhaseBound, cover_counts, phase_bound
from .covers import Cover, rational_power, tile_constants
from .graphs import SymbolicGraph, symbolic_graph
from .model import Access, Move, Point, Program, Word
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


@dataclass(frozen=True)
class StatementCertificate:
    """Certify one statement's phase counts: its work, the intermediates charged artificially, their scope and a count per cover.

    >>> from deinsum import gemm
    >>> proof, = analyze_io(gemm(3, 3, 3), capacity=3).certificate.statements
    >>> (proof.statement, proof.work, proof.marked, proof.artificial, [(c.value, c.budget) for c in proof.counts])
    ('C', 27, (), 0, [(39, 6)])
    """

    statement: str
    work: int
    marked: tuple[str, ...]
    artificial: int
    scope: str
    counts: tuple[PhaseBound, ...]


@dataclass(frozen=True)
class Certificate:
    """Certify a reported lower bound: the compulsory floor, each statement's counts and the term claimed.

    ``rule`` spells the recomputation rule the counts are read under, the
    strict rule for the compute-once family's certificate, and ``claimed``
    names the term reported: the compulsory floor, or the phase count of one
    statement. ``explanation`` says which term is claimed and why.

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
    statements: tuple[StatementCertificate, ...]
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

    >>> from deinsum import gemm
    >>> reference, = analyze_io(gemm(3, 3, 3), capacity=3).soap_reference
    >>> (reference.group, reference.required_data, reference.work, reference.branch, reference.responder)
    ('C', 'i*k + k*j + i*j', 'i*j*k', 'solver', 'vertex enumeration')
    >>> reference.budget, reference.lengths, reference.count.value
    (Fraction(9, 1), (Fraction(1, 2), Fraction(1, 2), Fraction(1, 2)), 30)
    >>> abs(float(reference.intensity[0]) - 0.86602540) < 1e-8, abs(float(reference.inner_tile[0][0]) - 1.73205081) < 1e-8
    (True, True)
    """

    group: str
    statements: tuple[str, ...]
    inputs: tuple[str, ...]
    variables: tuple[str, ...]
    required_data: str
    work: str
    branch: str
    responder: str | None
    intensity: tuple[Fraction, Fraction] | None
    budget: Fraction | None
    lengths: tuple[Fraction, ...] | None
    inner_tile: tuple[tuple[Fraction, Fraction], ...] | None
    leading_term: tuple[Fraction, Fraction] | None
    count: PhaseBound | None


@dataclass(frozen=True)
class Group:
    """Describe one selected statement and the proof used for it.

    >>> from deinsum import gemm
    >>> (group,) = analyze_io(gemm(3, 3, 3), capacity=3).groups
    >>> group.statements, [access.name for access in group.projections], group.tile
    (('C',), ['A', 'B', 'C'], BoxOrder(statement='C', sides={'i': 1, 'j': 1}, supply=None, hold={}, within_step=None))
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
    whenever one of its statement's updates fits, but the other statements
    of the order each run as one group, so a report reaches this outcome
    when such a group needs more words than the capacity, as the group
    making all of MTTKRP's x does at four words.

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
    >>> outcome = analyze_io(mttkrp(8, 2, 2, 2), capacity=4, recomputation=False).candidate()
    >>> isinstance(outcome, NoFit), len(outcome.misses)
    (True, 10)
    >>> [(miss.order.label, miss.counted.peak) for miss in outcome.misses[:3]]
    [('statement order, store and release', 11), ('statement order, retain intermediates', 11), ('u in boxes of i by 1, l by 1', 6)]
    >>> analyze_io(mttkrp(8, 2, 2, 2), capacity=4).candidate().order.label  # A rule permitting x again fits the one-word box.
    'u in boxes of i by 1, l by 1, x made in the box, w held for jk'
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
    statement's counts, the certified covers they used and the continuous
    ``soap_reference`` derived from the declaration. ``candidate`` counts each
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

    Every statement is asked the same question, how much traffic every
    schedule must pay at this capacity: the compulsory floor or the capacity
    term of a phase count under each certified cover of its accesses,
    whichever is larger, with the term claimed named. The covers come from
    the incidence of the statement's accesses through the cover proposer
    ``solver``, admitted only by the exact check; the default proposer
    enumerates vertices exactly. The symbolic parts read the declaration
    alone: no point, trace or numerical input is enumerated before a
    candidate is requested, and the fallback is statement order with
    release between statements.

    >>> from deinsum import Access, Statement, Program, gemm
    >>> weighted = Program({"i": 2, "k": 3}, (
    ...     Statement(Access("A", "ik"), Access("v", "k"), Access("h", "i"), "k"),
    ...     Statement(Access("h", "i"), Access("w", "i"), Access("score", ""), "i")), ("score",))
    >>> report = analyze_io(weighted, capacity=5)
    >>> report.lower_bound, report.certificate.claimed, [s.name for s in report.strategies]
    (12, 'compulsory floor', ['reuse', 'recompute'])
    >>> report = analyze_io(gemm(3, 3, 3), capacity=3)
    >>> report.lower_bound, report.certificate.claimed, [g.tile for g in report.groups]
    (39, 'phase count of C', [BoxOrder(statement='C', sides={'i': 1, 'j': 1}, supply=None, hold={}, within_step=None)])
    """
    if type(capacity) is not int or capacity < 0:
        raise ValueError("capacity must be a nonnegative number of scalar words")
    permitted = resolve_rule(program, recomputation)
    rule = describe_rule(program, permitted)
    graph = symbolic_graph(program)
    analyzed = tuple(_analyze(program, name, capacity, solver, permitted, graph) for name in program.statements)
    every = _certificate(program, rule, analyzed, lambda statement: statement.every_trace)
    # The compute-once family is counted under the strict rule, which its traces satisfy by making each marked intermediate
    # once; its premises carry that bound to the report's rule. The permitted family's certificate is the report's own.
    reuse = _certificate(program, describe_rule(program, frozenset()), analyzed, lambda statement: True)
    certificates = {"reuse": (reuse.lower_bound, _premises(analyzed), reuse), "recompute": (every.lower_bound, (), every)}
    names = tuple(name for name in STRATEGIES if name != "recompute" or permitted)
    tiles = _tiles(statement.group for statement in analyzed)
    strategies = tuple(Strategy(name, candidate_orders(program, name, tiles), *certificates[name]) for name in names)
    return Report(program, capacity, rule, every.lower_bound, tuple(statement.group for statement in analyzed), strategies,
                  tuple(statement.reference for statement in analyzed), every, _infeasible(program, capacity))


@dataclass(frozen=True)
class _Analyzed:
    """Hold what one statement contributes to a report, and whether its strongest count covers every trace under the rule."""

    group: Group
    certificate: StatementCertificate
    reference: SoapReference
    every_trace: bool


def _analyze(program: Program, name: str, capacity: int, solver, permitted: frozenset[str], graph: SymbolicGraph) -> _Analyzed:
    """Count one statement's phases under its certified covers and derive its continuous reference."""
    statement = program.statement(name)
    counts = cover_counts(program, name, capacity, solver=solver)
    marked = tuple(access.name for access in statement.accesses if access.name in program.intermediates)
    strongest = counts[0] if counts else None
    certificate = StatementCertificate(name, program.work_of(name), marked,
                                       strongest.artificial if strongest else 0, strongest.scope if strongest else EVERY_TRACE, counts)
    reference = _reference(program, name, capacity, counts)
    group = Group((name,), statement.accesses, _explain(program, certificate, reference, graph),
                  tuple(count.cover for count in counts), strongest, _tile_order(program, name, reference))
    return _Analyzed(group, certificate, reference, not any(tensor in permitted for tensor in marked))


def _tile_order(program: Program, name: str, reference: SoapReference) -> BoxOrder | None:
    """Propose the integer box nearest the continuous reference: each tile length floored and clipped, on a statement with a reduction.

    >>> from deinsum import gemm
    >>> _tile_order(gemm(8, 8, 8), "C", analyze_io(gemm(8, 8, 8), capacity=8).soap_reference[0])
    BoxOrder(statement='C', sides={'i': 2, 'j': 2}, supply=None, hold={}, within_step=None)
    """
    if reference.branch != SOLVER or reference.inner_tile is None or not program.statement(name).reduction:
        return None
    free = [axis for axis in program.axes[name] if axis not in program.statements[name].reduction]
    # Each length is the floor of its enclosure's upper end, at least one and at most the extent.
    return BoxOrder(name, {axis: max(1, min(program.extents[axis], floor(reference.inner_tile[program.axes[name].index(axis)][1])))
                           for axis in free})


def _tiles(groups: Iterable[Group]) -> dict[str, BoxOrder]:
    """Map each statement to the box nearest its reference tile, for those with one."""
    return {group.tile.statement: group.tile for group in groups if group.tile is not None}


def _premises(analyzed: tuple[_Analyzed, ...]) -> tuple[str, ...]:
    """State, once per intermediate, the premise each compute-once count needs from a trace outside the strict rule."""
    marked = tuple(dict.fromkeys(statement.certificate.marked for statement in analyzed
                                 if statement.certificate.marked and not statement.every_trace))
    return tuple(f"traces of this family make each {', '.join(tensors)} once, so the strict rule's counts cover them under "
                 "the report's rule" for tensors in marked)


def _certificate(program: Program, rule: str, analyzed: tuple[_Analyzed, ...], covers) -> Certificate:
    """Combine the compulsory floor with the strongest count of each statement whose scope ``covers`` accepts, by maximum."""
    compulsory = program.compulsory
    read = sum(program.tensors[name].size for name in program.inputs)
    stored = sum(program.tensors[name].size for name in program.outputs)
    floor_text = (f"every legal trace reads each word of {', '.join(program.inputs)} once and stores each word of "
                  f"{', '.join(program.outputs)} once: {compulsory} transfers")
    claims = [(statement.certificate.counts[0].value, statement) for statement in analyzed
              if statement.certificate.counts and covers(statement)]
    best = max(claims, key=lambda claim: claim[0], default=None)
    if best is None or best[0] <= compulsory:
        claimed, explanation = "compulsory floor", (
            f"Compulsory traffic claimed: {floor_text}. No phase count above it holds for every trace under this rule. {FALLBACK}")
        return Certificate(program.inputs, program.outputs, read, stored, compulsory, rule, compulsory, claimed,
                           tuple(statement.certificate for statement in analyzed), explanation)
    claimed = f"phase count of {best[1].certificate.statement}"
    return Certificate(program.inputs, program.outputs, read, stored, compulsory, rule, best[0], claimed,
                       tuple(statement.certificate for statement in analyzed),
                       f"The {claimed} gives {best[0]} transfers, above the compulsory floor: {floor_text}.")


def _reference(program: Program, name: str, capacity: int, counts: tuple[PhaseBound, ...]) -> SoapReference:
    """Derive the continuous reference of one statement from its optimal cover, naming the branch by the same test as upstream."""
    statement = program.statement(name)
    axes = program.axes[name]
    inputs = tuple(dict.fromkeys(access.name for access in statement.accesses if access.name in program.inputs))
    reference = SoapReference(name, (name,), inputs, tuple(axes), " + ".join("*".join(access.axes) or "1" for access in statement.accesses),
                              "*".join(axes) or "1", NO_FREE_SYMBOLS, None, None, None, None, None, None, None)
    optimal = next((count.cover for count in counts if count.cover.optimal), None)
    if not axes:
        return reference
    if optimal is None:
        return replace(reference, branch=FREE_PARAMETER)
    cap = optimal.cap(statement.accesses)
    work = program.work_of(name)
    low, high = cap.intensity(capacity)
    if optimal.exponent == 1:
        return replace(reference, branch=CONSTANT_INTENSITY, intensity=(low, high),
                       leading_term=(Fraction(work) / high, Fraction(work) / low))
    budget = cap.continuous_budget(capacity)
    tile = _tile(optimal, budget, len(axes))
    count = None
    if budget.denominator == 1:
        strongest = next(count for count in counts if count.cover == optimal)
        count = phase_bound(capacity, work, (cap,), artificial=strongest.artificial, floor=strongest.compulsory, budget=int(budget),
                            scope=strongest.scope, charged=strongest.charged, cover=optimal)
    return replace(reference, branch=SOLVER, responder=optimal.proposer, intensity=(low, high), budget=budget,
                   lengths=optimal.lengths, inner_tile=tile, leading_term=(Fraction(work) / high, Fraction(work) / low), count=count)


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


def _explain(program: Program, certificate: StatementCertificate, reference: SoapReference, graph: SymbolicGraph) -> str:
    """Explain one statement's counts, the certified covers and the reference, with declared names."""
    name = certificate.statement
    accesses = program.statements[name].accesses
    floor = program.compulsory
    sizes = (f"Compulsory floor {floor}: read each input once ({_sizes(program, program.inputs)}) and store each final "
             f"output once ({_sizes(program, program.outputs)}).")
    made = "; ".join(f"{tensor} is made by statement {tensor} and read by {', '.join(graph.consumers(tensor)) or 'no statement'}"
                     for tensor in program.intermediates)
    made = (" Intermediates: " + made + ".") if made else ""
    if not certificate.counts:
        axes = program.axes[name]
        reason = "it has no axis" if not axes else (
            "no access depends on axis "
            + repr("".join(axis for axis in axes if all(axis not in access.axes for access in accesses))))
        return f"Compulsory traffic only for {name}: {reason}, so no cover bounds the work of a phase. {sizes}{made} {FALLBACK}"
    count = certificate.counts[0]
    cover = count.cover
    text = (f"Phase count of {name}: weights {_weights(cover.weights)} on ({', '.join(access.name for access in accesses)}) sum by "
            f"tensor to {', '.join(f'{tensor} {weight}' for tensor, weight in count.charged)}; exponent {cover.exponent}"
            + (", the least, certified by a primal/dual pair" if cover.optimal else "") + f", proposed by {cover.proposer}. ")
    if count.value > floor:
        text += (f"At X={count.budget} a phase holds at most {count.cap} updates, and {count.budget - count.capacity} marks in each "
                 f"of {count.full_phases} full phases" + (f" less {count.artificial} artificial" if count.artificial else "")
                 + f" bound traffic below by {count.value} transfers for {count.scope}. This exceeds the compulsory floor {floor}.")
    else:
        text += (f"Its capacity term is at most {count.term} transfers, at X={count.budget}, which does not exceed the compulsory "
                 f"floor {floor}; the floor is claimed for every legal trace under this rule.")
    for other in certificate.counts[1:]:
        text += (f" Also evaluated: weights {_weights(other.cover.weights)}, exponent {other.cover.exponent}, a term of at most "
                 f"{other.term} at X={other.budget}, proposed by {other.cover.proposer}.")
    if reference.branch == SOLVER:
        tile = "no attaining tile" if reference.inner_tile is None else (
            "tile " + " by ".join(_approximate(length) for length in reference.inner_tile) + f" on ({', '.join(reference.variables)})")
        streamed = program.statements[name].reduction
        text += (f" Continuous reference: intensity about {_approximate(reference.intensity)} at budget X={reference.budget}, "
                 f"{tile}" + (f", of which {streamed} is streamed in its stated order and not cut" if streamed else "")
                 + f", a leading term of about {_approximate(reference.leading_term)} transfers")
        if reference.count is not None:
            text += f"; the count at that budget is {reference.count.value}"
        text += "."
    elif reference.branch == CONSTANT_INTENSITY:
        text += (f" Continuous reference: exponent one, so the intensity tends to {_approximate(reference.intensity)} and no "
                 "continuous budget exists.")
    return text + f" {sizes}{made} {FALLBACK}"

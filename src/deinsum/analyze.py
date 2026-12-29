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
from collections.abc import Iterable, Iterator, Mapping, Sequence, Set
from dataclasses import dataclass, field, replace
from fractions import Fraction
from math import floor, lcm, prod

from .bounds import EVERY_TRACE, ChargedClass, PhaseBound, Scope, group_counts, phase_bound, supply_counts
from .covers import Cover, optimal_cover, rational_power, tile_constants
from .graphs import SymbolicGraph, candidate_groups, symbolic_graph
from .model import Access, Move, Point, Program, Statement, Word, _spelled
from .replay import Replay, Rule, describe_rule, replay, resolve_rule
from .schedules import STRATEGIES, BoxOrder, Order, StatementOrder, box_supplies, candidate_orders, least_cost, makes_once

# The branches upstream's ``SoapStatement.solve`` returns through, named as its recorder names them.
NO_FREE_SYMBOLS = "no_free_symbols"
CONSTANT_INTENSITY = "constant_intensity"
FREE_PARAMETER = "free_parameter"
SOLVER = "solver"
# The order every declaration supports, named in every explanation as the fallback it is.
FALLBACK = "Fallback: statement order, store and release, which every declaration supports."
# The features of a statement whose capacity term this stage leaves underived, named as the spec words them and in its order.
OFFSETS = "an access with offsets"
SEVERAL_OPERANDS = "several operands"
ONE_OPERAND = "one operand"
RULED_DOMAIN = "a ruled domain"
UPDATE_IN_PLACE = "an update in place"
SAME_STATEMENT_READ = "a same-statement read"
COMBINED = ("Each group's count bounds the whole program for any interleaving in its scope, since every legal trace runs "
            "that group's points; counts are combined by maximum, never summed, because groups can share transfers.")
TIGHTER_CAP = ("Each member gets the full budget. A tighter joint cap must allow every split of the budget and account "
               "for addresses shared by members.")


@dataclass(frozen=True)
class GroupCertificate:
    """Certify one group's phase counts: its statements, work, the intermediates charged artificially, their scope and a count per combination of covers.

    A group of one statement has a count under each of its certified covers;
    a group of several has one under each combination of its members'
    covers, whose caps are summed at the one budget. Every count of
    ``counts`` names a cover and needs each marked intermediate made once. A
    final-output consumer of a reduction-free product of two inputs also
    carries ``mixed``, its count for mixed supply, which needs no premise,
    and ``phase_local``, which holds only under the premise its scope
    states. Their covers and tensor charges are listed in ``classes``.
    ``claim`` names the strongest count that covers every trace under a
    rule, and never the phase-local one.

    >>> from deinsum import gemm, mttkrp
    >>> proof, = analyze_io(gemm(3, 3, 3), capacity=3).certificate.groups
    >>> (proof.statements, proof.work, proof.marked, [(c.value, c.budget) for c in proof.counts])
    (('C',), 27, (), [(39, 6)])
    >>> proof = analyze_io(mttkrp(8, 8, 8, 8), capacity=8).certificate.groups[1]
    >>> [(c.value, c.scope.covers(frozenset({'x'}))) for c in (proof.mixed, proof.phase_local)], proof.claim(frozenset({'x'}))[1]
    ([(1551, True), (3212, False)], 'mixed count of u')
    """

    statements: tuple[str, ...]
    work: int
    marked: tuple[str, ...]
    artificial: int
    scope: Scope
    counts: tuple[PhaseBound, ...]
    mixed: PhaseBound | None = None
    phase_local: PhaseBound | None = None

    def claim(self, permitted: Set[str]) -> tuple[PhaseBound, str] | None:
        """Return the strongest count that covers every trace under a rule permitting ``permitted`` to repeat, with its name."""
        candidates = [(count, f"phase count of {_name(self.statements)}") for count in self.counts if count.scope.covers(permitted)]
        if self.mixed is not None and self.mixed.scope.covers(permitted):
            candidates.append((self.mixed, f"mixed count of {_name(self.statements)}"))
        return max(candidates, key=lambda candidate: candidate[0].term, default=None)


@dataclass(frozen=True)
class Certificate:
    """Certify a reported lower bound: the compulsory floor, each group's counts and the term claimed.

    ``capacity`` records S even when no phase count applies.
    ``input_words`` and ``output_words`` are the compulsory floor's two
    parts: the input addresses a read names before any update overwrites
    them, and the addresses of the final outputs an update writes, an array
    updated in place leaving its other addresses unread or in slow memory.
    ``rule`` spells the recomputation rule the counts are read under, the
    strict rule for the compute-once family's certificate, and ``claimed``
    names the term reported: the compulsory floor, or the phase count of one
    group. ``explanation`` names the regime, the groups considered and the
    term claimed, and says why. ``no_trace`` is the evidence that the term
    claimed is the floor because nothing runs at the capacity: the
    prescribed update no legal trace can run (``Infeasible``), or, once the
    report's candidates are counted and none fits, the ``Miss`` of least
    peak, which says nothing of a trace outside the family; ``None``
    otherwise. The phase counts stay in ``groups`` as bounds for the
    capacities where a trace exists.

    >>> from deinsum import gemm
    >>> report = analyze_io(gemm(3, 3, 3), capacity=3)
    >>> (report.certificate.compulsory, report.certificate.claimed, report.certificate.lower_bound)
    (27, 'phase count of C', 39)
    >>> report = analyze_io(gemm(3, 3, 3), capacity=2)
    >>> (report.certificate.claimed, report.certificate.lower_bound, report.certificate.no_trace)
    ('compulsory floor', 27, Infeasible(point=Point(statement='C', indices=(0, 0, 0)), words=(Word(array='A', indices=(0, 0)), Word(array='B', indices=(0, 0)), Word(array='C', indices=(0, 0)))))
    """

    inputs: tuple[str, ...]
    outputs: tuple[str, ...]
    input_words: int
    output_words: int
    compulsory: int
    capacity: int
    rule: Mapping[str, bool]
    lower_bound: int
    claimed: str
    groups: tuple[GroupCertificate, ...]
    explanation: str
    no_trace: "Infeasible | Miss | None" = None


@dataclass(frozen=True)
class SoapReference:
    """Identify one group as a pinned upstream record does: expressions, intensity, budget, tile and leading term.

    The fields map one for one onto ``IOAnalysisSubgraph`` of the pinned
    code: the group, its statements and inputs, the variables, the
    required-data and work expressions, the intensity, the tile and the
    leading traffic term ``Q``. All are derived from the declaration; no
    reproduction record is read. ``branch`` names the return upstream takes
    by the same test on exact expressions (``None`` at zero capacity,
    where the package forms no reference), ``responder`` the proposer that
    answered a solver exchange, and the irrational quantities are enclosed
    between rationals certified by integer powers. ``count`` is the finite
    certificate of a single statement at an integer reference budget
    whose cap holds at least one update.

    A group of several statements has the reference of the fused statement
    upstream would form: its data is the group's external accesses, an
    intermediate produced and read only inside being omitted, and its work is
    the product of all their axes, which counts a product's multiplication
    inside its consumer's step where the declaration executes it as a point
    of its own. It has no finite certificate of its own; the group's counts
    stand beside it, under their members' covers. The work of a single ruled
    statement is spelled as the pin's ``count_V`` spells it, nested sums
    over its loops' triples (``_ruled_work``), not as the product of its
    symbols; the pin never clips a bound at the extent and sums an empty
    range's polynomial, which goes negative, where the package's count does
    the one and reads the other as empty, so ``work_counts`` gives both
    numbers where they differ, the package's first, and ``None`` where they
    agree or the group is not one ruled statement; the explanations repeat
    them.

    ``required_data`` lists operand and result occurrences for a single
    statement, and distinct external tensor/access pairs for a fused
    statement. Equal products need not refer to different storage.
    ``recorded_data`` is the semantic data (``_recorded``): one entry per
    array and access, the output of a reduction-free member dropped and of
    a reducing one kept at its size, then the terms of low degree dropped.
    The pinned code's simplification keeps it wherever the declaration
    settles every access. Where it does not, the pass may state something
    else, and ``beyond`` names what, a clause; ``None`` where the
    declaration settles the pass's own value (``_data_scope``). The
    explanation repeats the clause beside the data.

    >>> from deinsum import Access, Program, Statement, fusion, mttkrp
    >>> [(r.required_data, r.recorded_data, r.beyond) for r in analyze_io(fusion(8, 8, 8), capacity=8).soap_reference]
    [('i*j*k + k + i*j', 'i*j*k + i*j', None), ('i*j + j + i', 'i*j + j + i', None), ('i*j*k + k + j + i', 'i*j*k', None)]
    >>> reference = analyze_io(mttkrp(8, 8, 8, 8), capacity=8).soap_reference[0]
    >>> reference.required_data, reference.recorded_data, reference.beyond  # x is written without reducing: its own term goes.
    ('j*l + k*l + j*k*l', 'j*l + k*l', None)
    >>> scalar = Program({"i": 2, "k": 3}, [Statement(Access("A", "ik"), Access("v", "k"), Access("h", "i"), "k"),
    ...                                    Statement(Access("h", "i"), Access("w", "i"), Access("score", ""), "i")], ("score",))
    >>> analyze_io(scalar, capacity=5).soap_reference[1].beyond
    'the pinned pass states no data for a statement with a scalar output'
    """

    group: str
    statements: tuple[str, ...]
    inputs: tuple[str, ...]
    variables: tuple[str, ...]
    required_data: str
    recorded_data: str
    work: str
    branch: str | None
    beyond: str | None = None  # What the pinned pass may state beyond recorded_data where the declaration does not settle it.
    work_counts: tuple[int, int] | None = None  # For one ruled statement whose counts differ: the package's, each bound cut at the extent and an empty range counted empty, then the pin's count_V over the declared ranges, which does neither.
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

    ``covers`` lists the certified covers of the group's counts and supply
    classes, each once. ``bound`` is the strongest member-cover count in
    its own scope or ``None`` without one. Use ``GroupCertificate.claim``
    to include mixed supply and filter by rule. ``tile`` is the integer box nearest
    the reference tile: a statement's own box for a group of one, and for
    a pair joined by one product that only its consumer reads, the box of
    that consumer supplying the product, the fused tile read on the
    consumer's free axes with at most one reduction cut. The cut names
    the actual block boundary, which can fall just outside a full axis.
    Any other group of several proposes none: no one of its boxes runs
    exactly its points. ``explanation`` compares each raw term with the
    compulsory floor and checks its scope under the report's rule. The
    certificate names the selected whole-program bound.

    >>> from deinsum import gemm, mttkrp
    >>> (group,) = analyze_io(gemm(3, 3, 3), capacity=3).groups
    >>> group.statements, [access.name for access in group.projections], group.tile
    (('C',), ['A', 'B', 'C'], BoxOrder(statement='C', sides={'i': 1, 'j': 1}, supply=None, hold={}, within_step=None, lines={}, reduction_sides={}))
    >>> group.bound.value, [cover.proposer for cover in group.covers]
    (39, ['vertex enumeration'])
    >>> report = analyze_io(mttkrp(8, 8, 8, 8), capacity=64)
    >>> [(group.statements, group.tile) for group in report.groups]  # u's own tile is 8 by 8; the pair's reads 4 by 4 by 4 by 8 and cuts k.
    [(('x',), None), (('u',), BoxOrder(statement='u', sides={'i': 8, 'l': 8}, supply=None, hold={}, within_step=None, lines={}, reduction_sides={})), (('x', 'u'), BoxOrder(statement='u', sides={'i': 4, 'l': 8}, supply='x', hold={}, within_step=None, lines={}, reduction_sides={'k': 4}))]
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
    bound to the report's rule. The ``recompute`` family's certificate is
    the report's ``bounds``, read under the report's rule and covering
    every trace, so it needs no hypothesis.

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
    (1551, {'x': True}, ())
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
class _Peak:
    """Keep the evidence of a capacity miss without a larger memory's traffic."""

    peak: int
    resident_at_peak: tuple[Word, ...]
    peak_at: Point | Move | None


@dataclass(frozen=True, init=False)
class Miss:
    """Report one generated order that exceeded the capacity, with the words resident at its peak.

    A report returns a ``NoFit`` of these when none of its orders fits,
    which does not prove the program infeasible: only an update whose own
    distinct words exceed the capacity does. ``counted`` retains only the
    peak and its witnesses, since this order has no cost at the requested
    capacity.

    >>> from deinsum import gemm, replay, trace_in_statement_order
    >>> p = gemm(2, 2, 2)
    >>> trace = trace_in_statement_order(p, release=True)
    >>> miss = Miss(StatementOrder(release=True), replay(p, None, p.total_words, trace))
    >>> miss.order.label, miss.counted.peak, miss.counted.peak_at
    ('statement order, store and release', 6, Point(statement='C', indices=(0, 1, 0)))
    >>> len(miss.counted.resident_at_peak)
    6
    """

    order: Order
    counted: _Peak

    def __init__(self, order: Order, counted: Replay):
        """Extract the peak reached by a full legality check of the order."""
        object.__setattr__(self, "order", order)
        object.__setattr__(self, "counted", _Peak(counted.peak, counted.resident_at_peak, counted.peak_at))


@dataclass(frozen=True)
class NoFit:
    """Report that no generated order fits the capacity, which does not prove the program infeasible.

    >>> from deinsum import mttkrp
    >>> analyze_io(mttkrp(8, 2, 2, 2), capacity=4, recomputation=False).candidate().order.label  # x in lines of j fits four words.
    'u in boxes of i by 1, l by 2, x made in lines of j'
    >>> from deinsum import Access, Program, Statement
    >>> outer = Program({"k": 4, "l": 4}, [Statement(Access("A", "k"), Access("B", "l"), Access("s", ""), "kl")], ("s",))
    >>> outcome = analyze_io(outer, capacity=5).candidate()  # The statement has no free axis to cut, so no box is offered.
    >>> isinstance(outcome, NoFit), len(outcome.misses)
    (True, 2)
    >>> [(miss.order.label, miss.counted.peak) for miss in outcome.misses]
    [('statement order, store and release', 6), ('statement order, retain intermediates', 6)]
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

    ``bounds`` is the counts' certificate, and it never moves: the
    compulsory floor or the strongest phase count that holds for every
    trace the rule permits, whichever is larger, a bound for the
    capacities where a trace exists. ``certificate`` and ``lower_bound``
    move. They are the counts' until the counting has shown that nothing
    fits at this capacity, and the compulsory floor's certificate once it
    has, naming the evidence in ``no_trace``. Two kinds of evidence, met
    in this order: from construction, an update whose distinct words
    exceed the capacity, which the declaration alone shows and which
    leaves no legal trace, the floor's certificate being the report's from
    then; and only once ``candidate()`` has been counted over every
    strategy and no order of the family fits, the miss of least peak,
    which proves nothing of a trace outside the family. Before that
    counting the number is the counts', which may stand above the floor;
    after it, it falls to the floor. A named strategy's
    ``candidate("reuse")`` answers for that family alone and leaves the
    evidence unset. ``groups`` explain each
    candidate group's counts, the certified covers they used and the
    continuous ``soap_reference`` derived from the declaration, one per
    group in the same order. ``fallback`` is the fallback order's own
    replay. ``candidate`` counts each strategy's generated orders without
    values once and keeps the selection of each request;
    ``candidate_trace`` then makes a fresh trace of the selection for an
    independent numerical replay under ``recomputation``.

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
    >>> from deinsum import NoFit, lu
    >>> report = analyze_io(lu(5), capacity=5)  # Nothing runs at five words, and the declaration alone does not show it.
    >>> (report.lower_bound, report.certificate.claimed, report.certificate.no_trace)
    (40, 'compulsory floor', None)
    >>> isinstance(report.candidate("reuse"), NoFit), report.certificate.no_trace is None  # A named strategy's answer is not the family's exhaustion.
    (True, True)
    >>> isinstance(report.candidate(), NoFit), len(report.strategies)  # Counted over every strategy.
    (True, 1)
    >>> (report.lower_bound, report.certificate.claimed, report.certificate.no_trace.counted.peak, report.bounds.no_trace)
    (40, 'compulsory floor', 17, None)
    """

    program: Program
    capacity: int
    recomputation: Mapping[str, bool]
    groups: tuple[Group, ...]
    strategies: tuple[Strategy, ...]
    soap_reference: tuple[SoapReference, ...]
    bounds: Certificate
    _impossible: Infeasible | None = field(repr=False, compare=False)
    _counts: dict[tuple[str, int], Candidate | Miss] = field(default_factory=dict, repr=False, compare=False)
    _selections: dict[str | None, Outcome] = field(default_factory=dict, repr=False, compare=False)
    _proved: Certificate | None = field(default=None, repr=False, compare=False)  # The floor's certificate where the declaration alone shows that no legal trace exists; made at construction.
    _unfitted: Certificate | None = field(default=None, repr=False, compare=False)  # The floor's certificate once the candidates are counted over every strategy and none fits.

    @property
    def certificate(self) -> Certificate:
        """Return the certificate claimed, which moves: the counts' until the counting has shown that nothing fits at this capacity, then the compulsory floor's certificate naming the evidence in ``no_trace``; or the floor's from construction where the declaration alone shows it.

        From construction the floor is claimed where the declaration alone
        shows that no legal trace exists, an update that cannot fit. The
        family's exhaustion shows only by counting: once ``candidate()``,
        over every strategy, has answered ``NoFit``, the floor is claimed
        with the miss of least peak as evidence, and until then the
        certificate is ``bounds``, whose number may stand above the floor. A
        named strategy's selection is not read, since it proves nothing of
        the family. ``bounds`` itself never moves.
        """
        if self._proved is not None:
            return self._proved
        chosen = self._selections.get(None)
        return self._claim_floor(chosen) if isinstance(chosen, NoFit) else self.bounds

    @property
    def lower_bound(self) -> int:
        """Return the certificate's lower bound in scalar words, the only lower bound that moves.

        It falls to the compulsory floor once the candidates are counted
        over every strategy and none fits, where the counts stood above it.
        ``bounds`` and a ``Strategy``'s ``lower_bound`` never move.
        """
        return self.certificate.lower_bound

    def _claim_floor(self, unfit: NoFit) -> Certificate:
        """Claim the compulsory floor where no order of the family fits, counting the certificate once per report."""
        if self._unfitted is None:
            analyzed = tuple(_Analyzed(group, proof, reference)
                             for group, proof, reference in zip(self.groups, self.bounds.groups, self.soap_reference, strict=True))
            permitted = frozenset(name for name, allowed in self.recomputation.items() if allowed)
            object.__setattr__(self, "_unfitted", _certificate(self.program, self.capacity, analyzed, permitted, unfit))
        return self._unfitted

    def candidate(self, strategy: str | None = None) -> Outcome:
        """Select the least-cost fitting candidate of one strategy or of all, counting each strategy's orders once."""
        if strategy not in self._selections:
            self._selections[strategy] = self._select(strategy)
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
        return self._count(self.strategies[0], 0)

    def candidate_trace(self, strategy: str | None = None) -> Iterator[Move | Point]:
        """Make a fresh trace of the selected candidate, or raise ValueError naming the words that prevent one."""
        chosen = self.candidate(strategy)
        if not isinstance(chosen, Candidate):
            raise ValueError(f"no candidate trace at {self.capacity} words: {_describe(chosen)}")
        return chosen.order.trace(self.program)

    def _select(self, strategy: str | None) -> Outcome:
        """Return the proved-infeasible update, else the least-cost fitting order or the misses, from counts kept per strategy."""
        families = [s for s in self.strategies if strategy is None or s.name == strategy]
        if not families:
            raise ValueError(f"unknown strategy {strategy!r}; this report offers {tuple(s.name for s in self.strategies)}")
        if self._impossible is not None:
            return self._impossible
        measured = [self._count(family, i) for family in families for i in range(len(family.orders))]
        best = least_cost((entry, entry.counted) for entry in measured if isinstance(entry, Candidate))
        return best[0] if best else NoFit(tuple(entry for entry in measured if isinstance(entry, Miss)))

    def _count(self, family: Strategy, index: int) -> Candidate | Miss:
        """Check one offered order to the end, even on a miss, caching only its result at this capacity."""
        key = family.name, index
        if key not in self._counts:
            order = family.orders[index]
            run = replay(self.program, None, self.program.total_words, order.trace(self.program), family.certificate.rule)
            self._counts[key] = Candidate(family.name, order, run) if run.peak <= self.capacity else Miss(order, run)
        return self._counts[key]


def analyze_io(program: Program, capacity: int, *, recomputation: Rule = True, solver=None) -> Report:
    """Bind a declaration, a capacity and one snapshot of the rule, then bound traffic and offer candidates on request.

    Every candidate group, each statement alone and each connected set of
    statements (``candidate_groups``), is asked the same question, how much
    traffic every schedule must pay at this capacity: the compulsory floor
    or the capacity term of a phase count under the group's certified covers,
    whichever is larger, with the term claimed named. A count bounds every
    legal trace at the capacity, of which there may be none: where an
    update cannot fit, no legal trace exists, and the report claims the
    floor and names the update; where the candidates, once counted, fit
    nothing, it claims the floor and names the miss of least peak, and
    until they are counted its number is the counts'. The covers come from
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
    (39, 'phase count of C', [BoxOrder(statement='C', sides={'i': 1, 'j': 1}, supply=None, hold={}, within_step=None, lines={}, reduction_sides={})])
    >>> analyze_io(gemm(3, 3, 3), capacity=2).lower_bound  # No legal trace exists at two words: the floor, not the count.
    27
    """
    if type(capacity) is not int or capacity < 0:
        raise ValueError("capacity must be a nonnegative number of scalar words")
    permitted = resolve_rule(program, recomputation)
    graph = symbolic_graph(program)
    analyzed = tuple(_analyze_group(program, group, capacity, solver, graph, permitted) for group in candidate_groups(program))
    every = _certificate(program, capacity, analyzed, permitted)
    rule = every.rule
    # The compute-once family is counted under the strict rule, which its traces satisfy by making each marked intermediate
    # once; its premises carry that bound to the report's rule. The permitted family's certificate is ``bounds``, the counts' own.
    reuse = _certificate(program, capacity, analyzed, frozenset()) if permitted else every
    certificates = {"reuse": (reuse.lower_bound, _premises(analyzed, permitted), reuse), "recompute": (every.lower_bound, (), every)}
    names = tuple(name for name in STRATEGIES if name != "recompute" or permitted)
    tiles = _tiles(entry.group for entry in analyzed)
    strategies = tuple(Strategy(name, candidate_orders(program, name, tiles, recomputation=rule), *certificates[name]) for name in names)
    impossible = _infeasible(program, capacity)
    # Where the declaration alone shows that no legal trace exists, the floor's certificate is the report's from construction.
    proved = _certificate(program, capacity, analyzed, permitted, impossible) if impossible is not None else None
    return Report(program, capacity, rule, tuple(entry.group for entry in analyzed), strategies,
                  tuple(entry.reference for entry in analyzed), every, impossible, _proved=proved)


@dataclass(frozen=True)
class _Analyzed:
    """Hold what one candidate group contributes to a report."""

    group: Group
    certificate: GroupCertificate
    reference: SoapReference


def _analyze_group(
    program: Program, group: tuple[str, ...], capacity: int, solver, graph: SymbolicGraph, permitted: Set[str],
) -> _Analyzed:
    """Count one candidate group's phases under its certified covers and derive its continuous reference.

    A group holding a feature whose capacity term is not derived (``_underived``)
    is counted in no phase: the compulsory floor bounds it, its explanation
    names the features, and no tile or finite count is derived from its
    reference.
    """
    statements = tuple(program.statement(name) for name in group)
    lacking = _underived(program, group)
    counts = group_counts(program, group, capacity, solver=solver) if capacity and not lacking else ()
    mixed = local = None
    if len(group) == 1 and counts:
        supplied = supply_counts(program, group[0], counts, capacity, solver=solver)
        if supplied:
            mixed, local = supplied
    marked = tuple(dict.fromkeys(access.name for statement in statements for access in statement.accesses if access.name in program.intermediates))
    strongest = counts[0] if counts else None
    certificate = GroupCertificate(group, sum(program.work_of(statement.output.name) for statement in statements), marked,
                                   strongest.artificial if strongest else 0, strongest.scope if strongest else EVERY_TRACE, counts, mixed, local)
    reference, data = _reference(program, group, capacity, counts, graph, solver)
    if lacking:
        reference = replace(reference, count=None)
    covers = tuple(dict.fromkeys(part.cover for count in (*counts, mixed, local) if count for part in count.classes))
    tile = None if lacking else _tile_order(program, group, graph, reference)
    described = Group(group, tuple(access for statement in statements for access in statement.accesses),
                      _explain(program, certificate, reference, data, graph, tile, permitted), covers, strongest, tile)
    return _Analyzed(described, certificate, reference)


@dataclass(frozen=True)
class _Feature:
    """Name one feature of a statement whose capacity term is not derived, and the array it concerns, if any."""

    kind: str
    array: str | None = None

    def __str__(self) -> str:
        """Render the feature as an explanation names it, the array in brackets where there is one."""
        return f"{self.kind} ({self.array})" if self.array is not None else self.kind


def _underived(program: Program, group: Sequence[str]) -> tuple[_Feature, ...]:
    """Name the features of a group whose capacity term is not derived, one per statement and array they concern; ``()`` for a group without one.

    A statement reading an array through an access with offsets is one: the
    size of a translated projection is not derived. A statement of other
    than two operands is another: the counts are derived for two, with or
    without a function. A statement whose domain has a rule is a third: its
    work is counted and its floor exact, but no phase count is derived for
    a domain that is not a box. A statement that updates its array in place
    is a fourth: where the statement accumulates, its first step reads a
    word instead of creating one, and no phase count has been derived for
    that. A statement reading the array it writes through another access
    than its listed output, a stencil in time or an update in place like
    LU's, is a fifth: its reads depend on its own earlier updates, and no
    phase count has been derived for that. Every
    group holding the statement has its features, alone or with other
    statements.
    """
    features = []
    for name in group:
        statement = program.statement(name)
        features.extend(_Feature(OFFSETS, array) for array in dict.fromkeys(a.name for a in statement.accesses if a.has_offsets))
        count = len(statement.operands)
        if count > 2:
            features.append(_Feature(SEVERAL_OPERANDS, name))
        elif count == 1:
            features.append(_Feature(ONE_OPERAND, name))
        if statement.bounds:
            features.append(_Feature(RULED_DOMAIN, name))
        if program.updates_in_place(name):
            features.append(_Feature(UPDATE_IN_PLACE, name))
        if program.same_statement_reads(name):
            features.append(_Feature(SAME_STATEMENT_READ, name))
    return tuple(features)


def _tile_order(program: Program, group: Sequence[str], graph: SymbolicGraph, reference: SoapReference) -> BoxOrder | None:
    """Propose the integer box nearest the continuous reference: a statement's own box or the supplied box of a pair's consumer.

    Each length is the floor of its enclosure's upper end, at least one
    and at most the extent. A group of several is boxed only when one of
    its boxes runs exactly its points: a pair joined by one product that
    only its consumer reads, boxed as that consumer supplying the product,
    the fused tile read on the consumer's free axes and optionally
    cut on one of its reduction axes (``_cut``). The member boxed needs
    a reduction to stream and a free axis to cut.

    >>> from deinsum import gemm, mttkrp
    >>> _tile_order(gemm(8, 8, 8), ("C",), symbolic_graph(gemm(8, 8, 8)), analyze_io(gemm(8, 8, 8), capacity=8).soap_reference[0])
    BoxOrder(statement='C', sides={'i': 2, 'j': 2}, supply=None, hold={}, within_step=None, lines={}, reduction_sides={})
    >>> p = mttkrp(8, 8, 8, 8)
    >>> _tile_order(p, ("x", "u"), symbolic_graph(p), analyze_io(p, capacity=64).soap_reference[2])  # The fused tile, 4 by 4 by 4 by 8 on i, j, k, l.
    BoxOrder(statement='u', sides={'i': 4, 'l': 8}, supply='x', hold={}, within_step=None, lines={}, reduction_sides={'k': 4})
    """
    if reference.branch != SOLVER or reference.inner_tile is None:
        return None
    supply = None
    if len(group) == 1:
        name = group[0]
        if not program.statement(name).reduction:
            return None
    else:
        if len(group) != 2:  # Only a pair has a box, the supplied one, that runs exactly its points; a larger group's members pair off.
            return None
        inside = _internal(program, group, graph)
        if len(inside) != 1:
            return None
        supply = inside[0]
        readers = [member for member in group if any(access.name == supply for access in program.statement(member).operands)]
        if len(readers) != 1 or supply not in box_supplies(program, readers[0]):
            return None  # No box makes again a final output, or a product another statement reads.
        name = readers[0]
    free = list(program.free_axes(name))
    if not free:  # Every length of the tile streams in the reduction's order, so there is nothing to cut.
        return None
    return BoxOrder(name, {axis: _side(program, reference, axis) for axis in free}, supply=supply,
                    reduction_sides=_cut(program, name, reference) if supply is not None else {})


def _length(reference: SoapReference, axis: str) -> tuple[Fraction, Fraction]:
    """Enclose a reference tile's side on one axis as the continuous reference states it, before any extent clips it."""
    return reference.inner_tile[reference.variables.index(axis)]


def _side(program: Program, reference: SoapReference, axis: str) -> int:
    """Read a reference tile's side on one axis for execution: the floor of its enclosure's upper end, at least one and at most the extent."""
    return max(1, min(program.extents[axis], floor(_length(reference, axis)[1])))


def _ranked_reduction(program: Program, name: str, reference: SoapReference) -> list[str]:
    """Rank a statement's reduction axes by the reference tile's side on them before any extent clips it, the first on ties.

    The pinned ``SoapStatement.create_schedule`` ranks inner lengths at
    ``Ss = 100`` in solver order. With reductions it sets all other lengths
    to one before ``argmax``, so a free axis can win a tie at one. Only
    the local domain derived from the outer tile is rounded and clipped
    by ``init_decomposition``.

    Rank only declared reduction axes here, comparing upper ends of the
    certified enclosures at the report's capacity. They are monotone in
    the side and can tie within one 2⁻⁶⁴ grid cell. Stable sorting breaks
    ties in declared order. Only execution clips the side (``_side``).

    >>> from deinsum import mttkrp
    >>> p = mttkrp(8, 2, 8, 8)
    >>> _ranked_reduction(p, "u", analyze_io(p, capacity=64).soap_reference[2])  # Sides of four on j and k; j is declared first.
    ['j', 'k']
    """
    reduction = program.statement(name).reduction
    return sorted(reduction, key=lambda axis: _length(reference, axis)[1], reverse=True)


def _cut(program: Program, name: str, reference: SoapReference) -> dict[str, int]:
    """Express the second-ranked side as a cut into consecutive reduction blocks.

    Try a partial side above one. A full side still starts one block per
    outer index tuple (``BoxOrder.blocks``). The same runs are obtained
    by cutting the nearest nonunit outer axis by one, irrespective of
    which axis the reference streams. With no such axis there is only
    one run, already offered by the uncut box.

    >>> from deinsum import mttkrp
    >>> p = mttkrp(8, 8, 8, 8)
    >>> _cut(p, "u", analyze_io(p, capacity=8).soap_reference[2]), _cut(p, "u", analyze_io(p, capacity=64).soap_reference[2])
    ({'k': 2}, {'k': 4})
    >>> q = mttkrp(8, 2, 8, 8)
    >>> _cut(q, "u", analyze_io(q, capacity=64).soap_reference[2])  # j streams before its extent clips it; k by four.
    {'k': 4}
    >>> r = mttkrp(8, 8, 2, 8)
    >>> _cut(r, "u", analyze_io(r, capacity=64).soap_reference[2])  # All of k in each j.
    {'j': 1}
    """
    ranked = _ranked_reduction(program, name, reference)
    if len(ranked) < 2:
        return {}
    axis = ranked[1]
    side = _side(program, reference, axis)
    if side < program.extents[axis]:
        return {axis: side} if side > 1 else {}
    reduction = program.statement(name).reduction
    for outer in reversed(reduction[:reduction.index(axis)]):
        if program.extents[outer] > 1:
            return {outer: 1}
    return {}


def _tiles(groups: Iterable[Group]) -> tuple[BoxOrder, ...]:
    """List the box nearest each group's reference tile, for the groups with one; a box names the statement and supply it refers to."""
    return tuple(group.tile for group in groups if group.tile is not None)


def _premises(analyzed: tuple[_Analyzed, ...], permitted: Set[str]) -> tuple[str, ...]:
    """State, once per intermediate, the premise each compute-once count needs from a trace outside the strict rule."""
    marked = dict.fromkeys(name for entry in analyzed for name in entry.certificate.scope.made_once if name in permitted)
    return tuple(f"traces of this family make each {name} once, so the strict rule's counts cover them under "
                 "the report's rule" for name in marked)


def _least_peak(misses: Iterable[Miss]) -> Miss:
    """Return the miss of least peak, the evidence a family's exhaustion names."""
    return min(misses, key=lambda miss: miss.counted.peak)


def _evidence(unfit: Infeasible | NoFit) -> Infeasible | Miss:
    """Return the evidence that nothing runs at the capacity: the update no legal trace runs, or the miss of least peak among the family's orders."""
    return unfit if isinstance(unfit, Infeasible) else _least_peak(unfit.misses)


def _floor_regime(program: Program) -> tuple[Mapping[str, int], Mapping[str, int], str]:
    """Return the compulsory floor's addresses read and stored by array and the regime its sentence takes.

    ``"no input"`` where no array is read from slow memory, every array
    being written inside the program from the free zero, so the floor is
    the stores of the final outputs, each fresh and written whole;
    ``"whole"`` where each input is read and each final output stored
    whole; ``"addresses"`` where the floor counts the addresses a read
    names before any update overwrites them and those an update writes.
    """
    read_by, stored_by = program._compulsory_addresses()
    if not program.inputs:
        return read_by, stored_by, "no input"
    if _whole(program, read_by, program.inputs) and _whole(program, stored_by, program.outputs):
        return read_by, stored_by, "whole"
    return read_by, stored_by, "addresses"


def _certificate(
    program: Program, capacity: int, analyzed: tuple[_Analyzed, ...], permitted: frozenset[str], unfit: Infeasible | NoFit | None = None,
) -> Certificate:
    """Combine the compulsory floor with the strongest count of each group that covers every trace under the rule, by maximum; claim the floor alone where nothing runs at the capacity, naming the evidence ``unfit`` gives.

    A count bounds every legal trace at the capacity, of which there may be
    none: an update that cannot fit leaves no legal trace, and a family
    whose every order misses leaves no trace of its own. The floor is then
    the term claimed, the evidence is named in ``no_trace`` and the counts
    stay on the certificate as bounds for the capacities where a trace
    exists.
    """
    read_by, stored_by, regime = _floor_regime(program)
    compulsory = sum(read_by.values()) + sum(stored_by.values())
    inputs, outputs = program.inputs, program.outputs
    charged = f"{compulsory} transfer{'s' if compulsory != 1 else ''} {'are' if compulsory != 1 else 'is'} compulsory"
    if regime == "no input":
        floor_text = f"No array is read, and every legal trace stores each word of {_joined(outputs)} at least once: {charged}."
    elif regime == "whole":
        floor_text = (f"Every legal trace reads each word of {_joined(inputs)} at least once and stores each word of "
                      f"{_joined(outputs)} at least once: {charged}.")
    else:
        floor_text = (f"Every legal trace reads at least {sum(read_by.values())} words of {_joined(inputs)}, the addresses a read "
                      f"names before any update overwrites them, and stores at least {sum(stored_by.values())} words of "
                      f"{_joined(outputs)}, the addresses an update writes: {charged}.")
    words = f"{capacity} word{'s' if capacity != 1 else ''}"
    named = _evidence(unfit) if unfit is not None else None
    if isinstance(named, Infeasible):
        evidence = f"No legal trace exists at {words}: {_describe(named)}."
    elif named is not None:
        evidence = (f"No trace of the report's family fits {words}: the smallest peak its {len(unfit.misses)} orders reach is "
                    f"{named.counted.peak} words, in {named.order.label}; this proves nothing of a trace outside the family.")
    else:
        evidence = ""
    groups = tuple(entry.certificate for entry in analyzed)
    considered = f"Groups considered: {_names(group.statements for group in groups)}."
    claims = (group.claim(permitted) for group in groups)
    best = max((claim for claim in claims if claim is not None), key=lambda claim: claim[0].term, default=None)
    value, claimed = compulsory, "compulsory floor"
    lacking = tuple((feature, group.statements) for group in groups for feature in _underived(program, group.statements))
    said = []
    if best is not None:
        count, name = best
        said.append(f"The largest applicable capacity term is {count.term} transfers at X={count.budget} ({name})"
                    + (", a bound for the capacities where a trace exists." if unfit is not None else "."))
        if unfit is None and count.term > compulsory:
            value, claimed = count.value, name
    else:
        said.append("No evaluated phase count covers every trace under this rule.")
    if lacking:
        features = tuple(dict.fromkeys(feature for feature, _ in lacking))
        said.append(f"No capacity term is derived for {_joined(tuple(str(feature) for feature in features))}, "
                    f"so no phase count is taken of {_names(tuple(dict.fromkeys(group for _, group in lacking)))}.")
    comparison = " ".join(said)
    traffic_regime = "capacity-limited" if value > compulsory else "compulsory traffic"
    rule = describe_rule(program, permitted)
    repeats = [name for name, allowed in rule.items() if allowed]
    premise = f"This rule permits {_joined(repeats)} to repeat." if repeats else "Every point must execute once."
    clips = "".join(_work_text(entry.reference) for entry in analyzed)
    explanation = " ".join(piece for piece in (
        f"Selected lower bound: {value} transfers ({claimed}); regime: {traffic_regime} at this capacity (S={capacity}).", premise, floor_text,
        evidence, comparison, COMBINED, considered + clips, FALLBACK) if piece)
    return Certificate(inputs, outputs, sum(read_by.values()), sum(stored_by.values()), compulsory, capacity, rule,
                       value, claimed, groups, explanation, named)


def _product(axes: str) -> tuple[str, ...]:
    """Return the axis names of one product, sorted: the key two spellings of one access share."""
    return tuple(sorted(axes))


def _order(axis: str) -> tuple[int, str, int]:
    """Order one axis name as the pinned code's SymPy does: by the class it gives the name, then the name, then the name's index."""
    name = axis.rstrip("0123456789")
    kind = next((base + ord(name) - ord(first) for first, last, base in (("x", "z", 124), ("p", "w", 216), ("a", "o", 301))
                 if len(name) == 1 and first <= name <= last), 1000)
    return kind, name, int(axis[len(name):] or 0)


@dataclass(frozen=True)
class _Input:
    """One entry of a group's data as the pinned pass forms it: an array at one access, with the statement writing the array at that access, if any."""

    array: str
    axes: tuple[str, ...]
    spelled: str
    writer: str | None


@dataclass(frozen=True)
class _Data:
    """Keep a group's external projections, the intermediates made inside it and the pinned entries before like terms are combined."""

    external: tuple[Access, ...]
    internal: tuple[str, ...]
    kept: tuple[_Input, ...]


def _reference(
    program: Program, group: tuple[str, ...], capacity: int, counts: tuple[PhaseBound, ...], graph: SymbolicGraph, solver,
) -> tuple[SoapReference, _Data]:
    """Derive the continuous reference of one group, with its data as the pinned code keeps it, naming the branch by the same test as upstream.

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
    if len(group) > 1:  # Keep each distinct external tensor/access pair once across the fused statement.
        accesses = tuple(dict.fromkeys(accesses))
    variables = tuple(axis for axis in program.extents if any(axis in program.axes[statement.output.name] for statement in statements))
    inputs = tuple(dict.fromkeys(access.name for access in accesses if access.name in program.inputs))
    required = " + ".join("*".join(access.axes) or "1" for access in accesses) or "1"
    pinned = _pinned_inputs(program, statements, inside)
    beyond, nothing = _data_scope(program, statements, pinned, inside, graph)
    recorded, entries = _recorded(pinned, nothing)
    data = _Data(accesses, inside, entries)
    ruled = len(group) == 1 and bool(statements[0].bounds)
    work = _ruled_work(program, statements[0]) if ruled else "*".join(variables) or "1"
    work_counts = None
    if ruled:
        ours, theirs = program.work_of(group[0]), program._pinned_work(group[0])
        work_counts = (ours, theirs) if theirs != ours else None
    reference = SoapReference(group=";".join(group), statements=group, inputs=inputs, variables=variables, required_data=required,
                              recorded_data=recorded, work=work, branch=NO_FREE_SYMBOLS, beyond=beyond, work_counts=work_counts)
    if not capacity:
        return replace(reference, branch=None), data
    if not variables:
        return reference, data
    if len(group) == 1:
        # The counts carry the optimal cover; a group counted in no phase, or one without a certified cover, is read
        # through the proposer's own answer, which is None without one.
        optimal = (next((count.cover for count in counts if count.cover.optimal), None) if counts
                   else optimal_cover(program.incidence(group[0]), solver=solver))
        work = program.work_of(group[0])
    else:
        incidence = tuple(tuple(int(axis in access.axes) for axis in variables) for access in accesses)
        optimal = optimal_cover(incidence, solver=solver)
        work = prod(program.extents[axis] for axis in variables)
    if optimal is None:
        return replace(reference, branch=FREE_PARAMETER), data
    cap = optimal.cap(accesses)
    low, high = cap.intensity(capacity)
    leading = (Fraction(work) / high, Fraction(work) / low)
    if optimal.exponent == 1:
        return replace(reference, branch=CONSTANT_INTENSITY, intensity=(low, high), leading_term=leading), data
    budget = cap.continuous_budget(capacity)
    at_budget = None
    if counts and len(group) == 1 and budget.denominator == 1 and cap.floor(int(budget)):
        strongest = next(count for count in counts if count.cover == optimal)
        at_budget = phase_bound(capacity, work, (cap,), artificial=strongest.artificial, floor=strongest.compulsory, budget=int(budget),
                                scope=strongest.scope, cover=optimal, classes=((accesses, optimal, ()),))
    return replace(reference, branch=SOLVER, responder=optimal.proposer, intensity=(low, high), budget=budget,
                   lengths=optimal.lengths, inner_tile=_tile(optimal, budget, accesses), leading_term=leading, count=at_budget), data


def _ruled_work(program: Program, statement: Statement) -> str:
    """Spell the work of a ruled statement as the pin's count_V spells it: nested sums over each loop's (variable, start, end) triple in loop order.

    A triple is inclusive: the declared lower bound and one below the
    declared upper, an axis without a rule running from zero to one below
    its extent, which is spelled in uppercase as declared. The pin never
    clips, so a bound beyond the extent is spelled as declared where the
    package's count cuts it there: the uneven split's ``i+W`` past ``N``.

    >>> from deinsum import trmm, uneven_split
    >>> _ruled_work(trmm(2, 2), trmm(2, 2).statement("C"))
    'Sum(Sum(Sum(1, (k, 0, (i+1) - 1)), (j, 0, J-1)), (i, 0, I-1))'
    >>> _ruled_work(uneven_split(2, 2), uneven_split(2, 2).statement("s"))
    'Sum(Sum(1, (j, 0, (i+W) - 1)), (i, 0, I-1))'
    """
    declared = dict(statement.bounds)
    text = "1"
    for axis in reversed(program.loop_order(statement.output.name)):
        rule = declared.get(axis)
        if rule is None:
            lower, end = 0, f"{axis.upper()}-1"
        else:
            lower, upper = rule
            end = f"({upper}) - 1" if isinstance(upper, str) else str(upper - 1)
        text = f"Sum({text}, ({axis}, {lower}, {end}))"
    return text


def _pinned_inputs(program: Program, statements: Sequence[Statement], internal: Sequence[str]) -> tuple[_Input, ...]:
    """List the accesses the pinned pass sums for a group, one per array and access, in the order met.

    A statement's inputs are what it reads and, when it reduces, the
    accumulate edge of its own output. A merged statement drops the output
    of a member that does not reduce and keeps any other at one entry,
    whether a member reads it or its statement accumulates it, two spellings
    of one access being one entry (``concatenate_sdg_statements``).
    """
    inputs: dict[tuple[str, tuple[str, ...]], _Input] = {}
    for statement in statements:
        for access in (*statement.operands, statement.output) if statement.reduction else statement.operands:
            if access.name in internal and not program.statement(access.name).reduction:
                continue
            axes = _product(access.axes)
            written = access.name in program.statements and axes == _product(program.statement(access.name).output.axes)
            inputs.setdefault((access.name, axes), _Input(access.name, axes, "*".join(access.axes) or "1", access.name if written else None))
    return tuple(inputs.values())


def _recorded(inputs: Sequence[_Input], omitted: Sequence[_Input] = ()) -> tuple[str, tuple[_Input, ...]]:
    """Keep of a group's data the terms the pinned code keeps: those within one degree of the leading one, that degree capped at three, like terms added.

    The leading term is the greatest under the pinned code's order of the
    axis names (``simplify_dom_size``). Keep the individual entries for
    comparison with the declaration; ``omitted`` names those counted at nothing.

    >>> from deinsum import mttkrp
    >>> [reference.recorded_data for reference in analyze_io(mttkrp(2, 2, 2, 2), capacity=8).soap_reference]
    ['j*l + k*l', 'i*j*k + j*k*l + i*l', 'j*l + k*l + i*j*k + i*l']
    >>> square = Statement(output=Access("x", "i"), operands=(Access("x", "i"), Access("x", "i")), reduction="", function=lambda a, b: a * b)
    >>> double = Statement(output=Access("y", "i"), operands=(Access("x", "i"),), reduction="", function=lambda a: a + a)
    >>> analyze_io(Program({"i": 3}, [square, double], ("y",)), capacity=2).soap_reference[2].recorded_data  # No entry to sum.
    '0'
    """
    entries = [entry for entry in inputs if entry not in omitted]
    if not entries:
        return "0", ()
    axes = sorted({axis for entry in entries for axis in entry.axes}, key=_order)
    leading = max(entries, key=lambda entry: tuple(axis in entry.axes for axis in axes))
    top = min(len(leading.axes), 3)
    kept = tuple(entry for entry in entries if len(entry.axes) >= top - 1)
    spellings: dict[tuple[str, ...], str] = {}
    for entry in kept:
        spellings.setdefault(entry.axes, entry.spelled)
    sizes = Counter(entry.axes for entry in kept)
    return " + ".join((f"{count}*" if count > 1 else "") + spellings[key] for key, count in sizes.items()), kept


def _data_scope(
    program: Program, statements: Sequence[Statement], inputs: Sequence[_Input], internal: Sequence[str], graph: SymbolicGraph,
) -> tuple[str | None, tuple[_Input, ...]]:
    """Return what the pinned pass may state beyond a group's data and the entries it counts at nothing, or ``(None, ())`` where the declaration settles every access.

    The pass counts an access at its size unless a scope writes its array
    at that access: the loops of the scope that the access does not index
    then become its SSA dimensions, chosen by the SDFG's loop structure
    (``_get_SSA_dim``), and outside the pass's first regime such an access
    counts its size times one more than the first of them, or its size when
    the statement itself updates the array and nothing when that entry
    carries no dimension (``calculate_dominator_size``). In that regime
    every array counts at its size: no input touches every axis, and each
    array's dimensions are all output axes. So the declaration settles an
    access that nothing writes, that indexes every loop of its readers,
    that takes that regime, or that is a member's own accumulate edge. An
    array a member writes and another reads counts nothing or its size by
    the reader's loops; a statement of a scalar output gets none, and so
    does a group whose every access is to an intermediate it makes and
    reads inside, the pass having no entry to sum. That last sentence says
    the pass may state no data, not that it does: no capture holds such a
    program, and ``beyond`` names what the pass may state.
    """
    if any(not statement.output.axes for statement in statements):
        return "the pinned pass states no data for a statement with a scalar output", ()
    if any(not graph.consumers(tensor) for tensor in internal):
        return "the pinned pass removes an intermediate nothing reads before it states any data", ()
    if not inputs:
        return "the pinned pass has no entry to sum for a group whose every access is to an intermediate it makes and reads inside, so it may state no data for it", ()
    members = {statement.output.name for statement in statements}
    outputs = {axis for statement in statements for axis in statement.output.axes}
    widest = max(len(entry.axes) for entry in inputs)
    symbols = {axis for entry in inputs for axis in entry.axes}

    def readers(entry: _Input) -> tuple[Statement, ...]:
        """Return the statements of the group reading an entry's array at its access."""
        return tuple(statement for statement in statements
                     if any(access.name == entry.array and _product(access.axes) == entry.axes for access in statement.operands))

    def carried(entry: _Input) -> set[str]:
        """Return the loops of an entry's readers that the entry does not index."""
        return {axis for statement in readers(entry) for axis in program.axes[statement.output.name]} - set(entry.axes)

    settled = {array: widest < len(symbols) and all(carried(entry) <= outputs for entry in inputs if entry.array == array)
               for array in {entry.array for entry in inputs}}
    nothing: list[_Input] = []
    limit = None
    for entry in inputs:
        reading = readers(entry)
        if entry.writer is None or not reading or (entry.writer in members and all(s.output.name == entry.array for s in reading)):
            continue  # Nothing writes it, nobody reads it, or it is a member's own accumulate edge: it counts its size.
        if settled[entry.array] or (entry.writer not in members and not carried(entry)):
            continue
        if entry.writer in members and not carried(entry):
            nothing.append(entry)  # The reader's entry carries no dimension while the statement updates the array.
            continue
        names = _joined([statement.output.name for statement in reading])
        if entry.writer in members:
            if _recorded(inputs, [*nothing, entry])[0] != _recorded(inputs, nothing)[0]:
                limit = f"the pinned pass counts {entry.array} at nothing or at its size, by the loops of {names}, so its data may differ"
        else:
            limit = f"the pinned pass may carry a loop of {names} on its read of {entry.array}, counting it beyond its size"
    return limit, tuple(nothing)


def _tile(cover: Cover, budget: Fraction, accesses: Sequence[Access]) -> tuple[tuple[Fraction, Fraction], ...] | None:
    """Enclose the equality tile only when each projection has its own tensor share."""
    # The cap charges a union per tensor. The access equations alone do not
    # certify that different reads project to the same set of addresses.
    if len({access.name for access in accesses}) != len(accesses):
        return None
    constants = tile_constants(cover)
    if constants is None:
        return None
    tile = []
    for factors, length in zip(constants, cover.lengths, strict=True):
        # Compare the entire side to one before rounding. Enclosing its
        # factors separately can straddle one even when the side is exact.
        degree = lcm(length.denominator, *(power.denominator for power in factors.values()))
        raised = budget ** int(length * degree)
        for prime, power in factors.items():
            raised *= Fraction(prime) ** int(power * degree)
        if raised < 1:
            return None
        tile.append(rational_power(raised, Fraction(1, degree)))
    return tuple(tile)


def _infeasible(program: Program, capacity: int) -> Infeasible | None:
    """Find a prescribed update whose distinct words exceed the capacity, from the declaration alone."""
    for name in program.statements:
        point, words = program.update_with_most_words(name)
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


def _sizes(program: Program, names: Iterable[str], counted: Mapping[str, int] | None = None) -> str:
    """List tensors with their word counts, such as ``A 6 words, score 1 word``, the counted addresses against the array's size where they differ."""
    said = []
    for name in names:
        size = program.tensors[name].size
        words = size if counted is None else counted[name]
        said.append(f"{name} {words} word{'s' if words != 1 else ''}" if words == size else f"{name} {words} of {size} words")
    return ", ".join(said)


def _whole(program: Program, counted: Mapping[str, int], names: Iterable[str]) -> bool:
    """Tell whether every address of each named array is counted, so that each is read or stored whole."""
    return all(counted[name] == program.tensors[name].size for name in names)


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
    """List the intermediates a group produces and only it reads: an intermediate with readers, all of them members."""
    members = set(group)
    return tuple(tensor for tensor in program.intermediates if tensor in members and graph.consumers(tensor)
                 and set(graph.consumers(tensor)) <= members)


def _supply(program: Program, group: Sequence[str], tensor: str, graph: SymbolicGraph, permitted: Set[str]) -> str:
    """Say where one projected tensor's words come from and go, as seen from inside the group."""
    readers = graph.consumers(tensor)
    # An array the group updates in place is written here, not created: the readers declared before the update
    # read its first version, an input's, so only later readers take what the statement writes.
    updated = tensor in group and program.updates_in_place(tensor)
    if updated:
        readers = tuple(reader for reader in readers if not program.precedes(reader, tensor))
    made = "updated in place" if updated else "created"
    here = tuple(reader for reader in readers if reader in group)
    later = tuple(reader for reader in readers if reader not in group)
    output = tensor in program.outputs
    if tensor not in group:
        if output:
            return f"{tensor} is incoming, a final output made outside this group and retained or loaded here"
        # A statement outside this group may still supply a word in the consumer's counting phase.
        said = f"{tensor} is incoming to this group from statement {tensor}, used directly, retained or loaded"
    elif here:
        said = f"{tensor} is {made} by {tensor} and read by {_joined(here)} inside this group"
        if later:
            said += f" and by {_joined(later)} outside it"
    elif later:
        said = f"{tensor} is {made} here and read by {_joined(later)} later"
    elif output:
        return (f"{tensor} is {made} here and is a final output, stored at least once" if updated
                else f"{tensor} is a final output, stored at least once")
    else:
        return f"{tensor} is {made} here and read by no statement, so no order of the report stores it"
    if output:
        return said + " and is a final output, stored at least once"
    permission = "may be remade" if tensor in permitted else "must be made once"
    return f"{said}; {tensor} {permission} under this rule"


def _supplies(program: Program, group: tuple[str, ...], graph: SymbolicGraph, permitted: Set[str]) -> str:
    """Say of each tensor a group projects whether its words are inputs, created or updated in place inside, incoming, needed later or a final output."""
    projected = _projected(program, group)
    inputs = tuple(tensor for tensor in projected if tensor in program.inputs)
    said = [] if not inputs else [f"{_joined(inputs)} {'are inputs' if len(inputs) > 1 else 'is an input'}, loaded"]
    # An array the group updates in place is an input and a tensor the group writes, so it is said of both.
    said += [_supply(program, group, tensor, graph, permitted)
             for tensor in projected if tensor not in inputs or (tensor in group and program.updates_in_place(tensor))]
    return "Projected words: " + "; ".join(said) + "."


def _explain(
    program: Program, certificate: GroupCertificate, reference: SoapReference, data: _Data, graph: SymbolicGraph, box: BoxOrder | None,
    permitted: Set[str],
) -> str:
    """Explain one group's counts, the certified covers and the reference, with declared names."""
    group = certificate.statements
    read_by, stored_by, regime = _floor_regime(program)
    floor = sum(read_by.values()) + sum(stored_by.values())
    if regime == "no input":
        sizes = f"Compulsory floor {floor}: read no word and store each final output once ({_sizes(program, program.outputs)})."
    elif regime == "whole":
        sizes = (f"Compulsory floor {floor}: read each input once ({_sizes(program, program.inputs)}) and store each final "
                 f"output once ({_sizes(program, program.outputs)}).")
    else:
        sizes = (f"Compulsory floor {floor}: read the addresses of each input that a read names before any update overwrites "
                 f"them once ({_sizes(program, program.inputs, read_by)}) and store each written address of each final output "
                 f"once ({_sizes(program, program.outputs, stored_by)}).")
    made = "; ".join(f"{tensor} is made by statement {tensor} and read by {', '.join(graph.consumers(tensor)) or 'no statement'}"
                     for tensor in program.intermediates)
    made = (" Intermediates: " + made + ".") if made else ""
    end = f"{_supplies(program, group, graph, permitted)} {sizes}{made} {FALLBACK}"
    if reference.branch is None:
        return f"No update fits zero words; no phase count or continuous reference is needed.{_data_text(reference, data)} {end}"
    lacking = _underived(program, group)
    if lacking:
        head = (f"Compulsory traffic only for {_name(group)}: {_joined(tuple(str(feature) for feature in lacking))}, whose "
                "capacity term is not derived, so no phase count is taken.")
    else:
        head = _uncovered(program, group) if not certificate.counts else _count_text(program, certificate, permitted)
    return f"{head}{_reference_text(program, reference, data, box, permitted)} {end}"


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


def _cover_text(part: ChargedClass) -> str:
    """Distinguish the certified weights on accesses from the charges on storage."""
    cover = part.cover
    roles = ", ".join(access.name for access in part.roles)
    shares = ", ".join(f"{tensor} {weight}" for tensor, weight in part.charged)
    if len({access.name for access in part.roles}) < len(part.roles):
        shares += " (one charge per tensor for the union of addresses)"
    least = ", the least, certified by a primal/dual pair" if cover.optimal else ""
    return (f"weights {_weights(cover.weights)} on ({roles}) sum by tensor to {shares}; "
            f"exponent {cover.exponent}{least}, proposed by {cover.proposer}")


def _term_text(count: PhaseBound, permitted: Set[str]) -> str:
    """Show the mark count, its comparison with the floor and its scope under this rule."""
    scope = count.scope
    arithmetic = f"Full phases × marks per phase: {count.full_phases} × {count.budget - count.capacity}"
    if count.artificial:
        arithmetic += f" less {count.artificial} artificial charges for creating {_joined(scope.made_once)}"
    if scope.phase_local is not None:
        applies = (f"is conditional on every consumed {scope.phase_local.product} being made in its consumer's counting phase "
                   f"at X={scope.phase_local.budget}; test the trace with phase_local_holds")
    elif scope.made_once:
        status = "applies" if scope.covers(permitted) else "not guaranteed"
        applies = f"requires {_joined(scope.made_once)} made once; {status} under this rule"
    else:
        applies = "applies under every rule"
    relation = "above" if count.term > count.compulsory else "below" if count.term < count.compulsory else "equal to"
    return (f"{arithmetic}. Raw term at X={count.budget}: {count.term}, {relation} the compulsory floor {count.compulsory}; "
            f"bound {count.value} transfers. The term {applies}.")


def _count_text(program: Program, certificate: GroupCertificate, permitted: Set[str]) -> str:
    """Say how a group's points are counted in phases, under which covers, and whether the count stands above the floor."""
    group = certificate.statements
    count = certificate.counts[0]
    if len(group) == 1:
        text = (f"Phase count of {_name(group)}: {_cover_text(count.classes[0])}. "
                f"At X={count.budget} a phase holds at most {count.cap} {'update' if count.cap == 1 else 'updates'}.")
    else:
        works = _joined([f"{member} {program.work_of(member)}" for member in group])
        text = (f"Phase count of {_name(group)}: {certificate.work} points, {works}; at X={count.budget} a phase holds at most "
                f"{count.cap} points, {_shares(group, count)}, summed.")
    text += f" {_term_text(count, permitted)}"
    if len(group) > 1:
        text += f" {TIGHTER_CAP}"
        text += "".join(f" {tensor} is read by {'both ' if len(who) == 2 else ''}{_joined(who)}: one address can serve "
                        "several members, and every load is a mark."
                        for tensor, who in _readers(program, group).items() if len(who) > 1)
    for other in certificate.counts[1:]:
        if len(group) == 1:
            description = _cover_text(other.classes[0])
        else:
            proposers = _joined(tuple(dict.fromkeys(cover.proposer for cover in other.covers)))
            description = f"{_shares(group, other)}, proposed by {proposers}"
        text += f" Also evaluated: {description}. {_term_text(other, permitted)}"
    if certificate.mixed is not None and certificate.phase_local is not None:
        text += _supply_text(certificate, permitted)
    return text


def _supply_text(certificate: GroupCertificate, permitted: Set[str]) -> str:
    """Say how a consumer's updates are counted by supply class: the mixed count, then the phase-local count as conditional."""
    mixed, local = certificate.mixed, certificate.phase_local
    product = local.scope.phase_local.product
    name = _name(certificate.statements)
    text = (f" Mixed supply of {product}: a phase holds at most {mixed.cap} of {name}'s updates at X={mixed.budget}. "
            f"Updates using {product} made in this phase and those using it from earlier phases each get the whole budget. "
            f"Creating {product} is not a mark. {_term_text(mixed, permitted)} ")
    made, incoming = mixed.classes
    text += (f"Local cap {made.cap}: {_cover_text(made)}. Incoming cap {incoming.cap}: {_cover_text(incoming)}. ")
    if local.classes[0].cover != made.cover:
        text += f"Phase-local cover: {_cover_text(local.classes[0])}. "
    else:
        text += "The phase-local count uses the same local cover. "
    return text + f"Phase-local cap {local.cap}. {_term_text(local, permitted)}"


def _shares(group: tuple[str, ...], count: PhaseBound) -> str:
    """Name each member's share of a phase: its cap at the budget under its cover."""
    return _joined([f"{member} {part.cap} under weights {_weights(part.cover.weights)} (exponent {part.cover.exponent})"
                    for member, part in zip(group, count.classes, strict=True)])


def _readers(program: Program, group: tuple[str, ...]) -> dict[str, tuple[str, ...]]:
    """Map each tensor the members read to the members reading it."""
    read = {member: tuple(access.name for access in program.statements[member].operands) for member in group}
    return {tensor: tuple(member for member in group if tensor in read[member])
            for tensor in dict.fromkeys(tensor for names in read.values() for tensor in names)}


def _box_text(program: Program, reference: SoapReference, box: BoxOrder, permitted: Set[str]) -> str:
    """Explain how the fused tile supplies the consumer and whether the rule admits this box."""
    consumer = program.statement(box.statement)
    reads = [_spelled(access) for access in consumer.operands if access.name == box.supply]
    text = f"the fused tile proposes a box of {box.statement} supplying {_joined(reads)}"
    if box.reduction_sides:
        ((axis, by),) = box.reduction_sides.items()
        stream, second = _ranked_reduction(program, box.statement, reference)[:2]
        if axis == second:
            text += f"; the tile also cuts {axis} by {by}, {stream} streaming as the reduction axis with the largest side"
        else:
            text += (f"; the reference streams {stream} and spans all of {second}; "
                     f"one block per outer index tuple cuts {axis} by one")
        text += f"; each block makes its own supply of {box.supply}"
    kind = "cut" if box.reduction_sides else "uncut"
    if makes_once(program, box.statement, box.sides, box.supply, reduction_sides=box.reduction_sides):
        return text + f"; the {kind} box makes each {box.supply} once"
    permission = "granted" if box.supply in permitted else "denied"
    return text + f"; the {kind} box requires permission to repeat {box.supply}, {permission} under this rule"


def _reference_text(program: Program, reference: SoapReference, data: _Data, box: BoxOrder | None, permitted: Set[str]) -> str:
    """Say what the continuous reference gives, what the reference of a fused statement leaves out, which box takes its tile, and what the pinned code keeps of the data."""
    group = reference.statements
    fused = ""
    if len(group) > 1:  # The fused statement leaves out what the group produces and reads itself; one box of a pair runs exactly its points.
        omitted = data.internal
        leaves = "nothing the group produces" if not omitted else f"{_joined(omitted)}, produced inside the group and read by no statement outside it"
        boxed = "no box of a member is derived from its tile" if box is None else _box_text(program, reference, box, permitted)
        fused = (f"; this is the reference of the fused statement: its data omits {leaves}, its work is the product of all "
                 f"the axes, and {boxed}")
    if reference.branch == SOLVER:
        tile = "no certified attaining tile" if reference.inner_tile is None else (
            "tile " + " by ".join(_approximate(length) for length in reference.inner_tile) + f" on ({', '.join(reference.variables)})")
        streamed = program.statements[group[0]].reduction if len(group) == 1 and reference.inner_tile else ""
        uncut = "; no box is derived, the statement having no free axis to cut" if len(group) == 1 and not program.free_axes(group[0]) else ""
        text = (f" Continuous reference: intensity about {_approximate(reference.intensity)} at budget X={reference.budget}, "
                f"{tile}" + (f", of which {streamed} is streamed in its stated order and not cut" if streamed else "")
                 + f", a leading term of about {_approximate(reference.leading_term)} transfers{fused}{uncut}.")
        if reference.count is not None:
            text += f" Finite count at the reference budget: {_term_text(reference.count, permitted)}"
    elif reference.branch == CONSTANT_INTENSITY:
        text = (f" Continuous reference: exponent one, so the intensity tends to {_approximate(reference.intensity)} and no "
                f"continuous budget exists{fused}.")
    elif reference.branch == NO_FREE_SYMBOLS:
        text = " Continuous reference: no free symbol, so there is no intensity, budget or tile."
    else:
        text = " Continuous reference: no certified cover of least exponent, so the budget is a free parameter and no tile is derived."
    return text + _work_text(reference) + _data_text(reference, data)


def _work_text(reference: SoapReference) -> str:
    """Say the work of a ruled statement as the package counts it and as the pin's count_V does, where the clip or an empty range tells them apart."""
    if reference.work_counts is None:
        return ""
    ours, theirs = reference.work_counts
    return (f" Work of {reference.statements[0]}: {ours} with each bound cut at the extent and an empty range counted empty, {theirs} "
            "under the pinned count_V, which does neither.")


def _data_text(reference: SoapReference, data: _Data) -> str:
    """Say which projections the data counts, which of them the pinned code's simplification keeps, and what the pass may state beyond them."""
    # Each pinned array/access entry can account for only one occurrence.
    # Equal monomials from other arrays cannot stand in for a missing one.
    remaining = {(entry.array, entry.axes): entry for entry in data.kept}
    dropped = []
    for access in data.external:
        if remaining.pop((access.name, _product(access.axes)), None) is None:
            dropped.append(f"{'*'.join(access.axes) or '1'} for {access.name}")
    parts = [f"dropping {_joined(dropped)}"] if dropped else []
    for entry in remaining.values():
        parts.append(f"counting {entry.array} at its output size" if entry.writer else f"including {entry.spelled} for {entry.array}")
    counted = f" Data {reference.required_data} counts every projection outside the group; the pinned code's "
    keeps = "the same terms" if not parts else f"{reference.recorded_data}, " + _joined(parts)
    if reference.beyond is None:
        return counted + f"simplification keeps {keeps}."
    return counted + f"degree rule on it keeps {keeps}; {reference.beyond}."

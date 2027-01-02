"""Derive legacy group certificates independently of references and schedules."""

from collections.abc import Sequence, Set
from dataclasses import dataclass

from .bounds import EVERY_TRACE, PhaseBound, Scope, _post_update_reads, group_counts, supply_counts
from .model import Program


# The features of a statement whose capacity term this stage leaves underived, named as the spec words them and in its order.
OFFSETS = "an access with offsets"
SEVERAL_OPERANDS = "several operands"
ONE_OPERAND = "one operand"
RULED_DOMAIN = "a ruled domain"
UPDATE_IN_PLACE = "an update in place"
SAME_STATEMENT_READ = "a same-statement read"
POST_UPDATE_READ = "a read after an in-place update"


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

    >>> from deinsum import analyze_io, gemm, mttkrp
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
    reasons: tuple[str, ...] = ()

    def claim(self, permitted: Set[str]) -> tuple[PhaseBound, str] | None:
        """Return the strongest count that covers every trace under a rule permitting ``permitted`` to repeat, with its name."""
        label = " with ".join(self.statements)
        candidates = [(count, f"phase count of {label}") for count in self.counts if count.scope.covers(permitted)]
        if self.mixed is not None and self.mixed.scope.covers(permitted):
            candidates.append((self.mixed, f"mixed count of {label}"))
        return max(candidates, key=lambda candidate: candidate[0].term, default=None)


def certify_group(program: Program, group: tuple[str, ...], capacity: int, *, solver=None) -> GroupCertificate:
    """Derive only the legacy group's verified counts, without references or tiles."""
    if not group or len(group) != len(set(group)) or type(capacity) is not int or capacity < 0:
        raise ValueError("name distinct statements and a nonnegative capacity")
    statements = tuple(program.statement(name) for name in group)
    lacking = underived(program, group)
    counts = group_counts(program, group, capacity, solver=solver) if capacity and not lacking else ()
    mixed = local = None
    if len(group) == 1 and counts:
        supplied = supply_counts(program, group[0], counts, capacity, solver=solver)
        if supplied:
            mixed, local = supplied
    marked = tuple(dict.fromkeys(access.name for statement in statements for access in statement.accesses if access.name in program.intermediates))
    strongest = counts[0] if counts else None
    reasons = tuple(map(str, lacking)) or (() if counts else ("no group cover count",))
    return GroupCertificate(group, sum(program.work_of(statement.output.name) for statement in statements),
                            marked, strongest.artificial if strongest else 0,
                            strongest.scope if strongest else EVERY_TRACE, counts, mixed, local, reasons)


@dataclass(frozen=True)
class _Feature:
    """Name one feature of a statement whose capacity term is not derived, and the array it concerns, if any."""

    kind: str
    array: str | None = None

    def __str__(self) -> str:
        """Render the feature as an explanation names it, the array in brackets where there is one."""
        return f"{self.kind} ({self.array})" if self.array is not None else self.kind


def underived(program: Program, group: Sequence[str]) -> tuple[_Feature, ...]:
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
        features.extend(_Feature(POST_UPDATE_READ, n) for n in _post_update_reads(program, statement))
    return tuple(features)

"""Derive a symbolic SOAP work cap and continuous intensity with exact certificates.

Separate the projection inequality, minimization of its continuous envelope,
and finite I/O accounting. A matching expression is not a schedule.
"""

from dataclasses import dataclass
from fractions import Fraction
from math import lcm, prod
from typing import Mapping

from ._symbolic_domain import Polynomial, dimension_map, domain_volume
from ._phase_algebra import PowerProduct, SymbolicTerm, continuous_intensity, monomial_cap
from .bounds import PhaseBound, phase_bound
from .covers import Cover, optimal_cover, tensor_weights, tile_constants
from .model import Access, Program


@dataclass(frozen=True)
class StatementVolume:
    """Record exact work and, for unshifted rectangles, per-access image sizes."""
    statement: str
    work: Polynomial | None
    images: tuple[tuple[Access, Polynomial], ...]


@dataclass(frozen=True)
class SymbolicReport:
    """Record the dimension map, domain volumes, proof inputs and exact continuous result.

    For a single fresh statement the certified cover bounds arbitrary sets
    of updates; repeated tensor names share their budget. The intensity is
    the infimum of this cap divided by X-S, not an attained maximum.
    `finite_bound` applies the counting-phase theorem at the given shape;
    `extent_violations` checks the proposed continuous equality box only.

    >>> from deinsum import gemm
    >>> report = analyze_symbolic(gemm(8, 8, 8))
    >>> report.budget_factor, report.intensity.enclosure({"S": 16})
    (Fraction(3, 1), (Fraction(2, 1), Fraction(2, 1)))
    >>> report.term.enclosure({"i": 8, "j": 8, "k": 8, "S": 16})
    (Fraction(256, 1), Fraction(256, 1))
    >>> report.extent_violations(100)
    ('i', 'j', 'k')
    """
    program: Program
    dimensions: tuple[tuple[str, str], ...]
    volumes: tuple[StatementVolume, ...]
    reasons: tuple[str, ...]
    cover: Cover | None = None
    cap: PowerProduct | None = None
    charges: tuple[tuple[str, Fraction], ...] = ()
    budget_factor: Fraction | None = None
    intensity: PowerProduct | None = None
    term: SymbolicTerm | None = None
    tile: tuple[tuple[str, PowerProduct], ...] = ()

    @property
    def values(self):
        """Return the declaration's concrete dimension values."""
        return {symbol: self.program.extents[axis] for axis, symbol in self.dimensions}

    def extent_violations(self, capacity: int):
        """Name sides outside [1, extent] at the proposed continuous budget, or None without an equality box."""
        if type(capacity) is not int or capacity < 1:
            raise ValueError("capacity must be a positive integer")
        if not self.tile:
            return None
        outside = []
        for axis, length in self.tile:
            power, degree = length.raised({"S": capacity})
            if power < 1 or power > self.program.extents[axis] ** degree:
                outside.append(axis)
        return tuple(outside)

    def _phase_cover(self, capacity: int) -> Cover:
        """Recheck the scope and cover before counting any finite phase."""
        if self.cover is None:
            raise ValueError("no phase certificate: " + "; ".join(self.reasons))
        if len(self.program.statements) != 1:
            raise ValueError("a phase certificate requires a single fresh statement")
        name, = self.program.statements
        statement = self.program.statement(name)
        if (len(statement.operands) != 2 or self.program.updates_in_place(name)
                or self.program.same_statement_reads(name) or any(a.has_offsets for a in statement.accesses)):
            raise ValueError("the declaration is outside the certified phase scope")
        incidence = self.program.incidence(name)
        powers = (Fraction(1),) * len(self.program.axes[name])
        if self.cover.incidence != incidence or self.cover.powers != powers:
            raise ValueError("the cover belongs to a different incidence or work powers")
        cover = Cover.certify(incidence, powers, self.cover.weights, self.cover.lengths, self.cover.proposer)
        if type(capacity) is not int or capacity < 1:
            raise ValueError("capacity must be a positive integer")
        if capacity < len(self.program.update_with_most_words(name)[1]):
            raise ValueError("capacity is too small for an update")
        return cover

    def finite_bound(self, capacity: int, *, budget: int | None = None) -> PhaseBound:
        """Count finite phases with exact rounding and compulsory traffic under the certified scope.

        For the supported single fresh statement there are no artificial
        charges, and every legal trace is covered. The continuous term alone
        omits the final incomplete phase and must not be used in its place.
        """
        cover = self._phase_cover(capacity)
        statement = self.program.statement(next(iter(self.program.statements)))
        return phase_bound(capacity, self.program.work, (cover.cap(statement.accesses),),
                           floor=self.program.compulsory, budget=budget, cover=cover,
                           classes=((statement.accesses, cover, ()),))


def _box(cover, accesses, axes, factor):
    """Derive a continuous equality box only for distinct charged projections.

    Exact prime-exponent solutions from tile_constants satisfy each access's
    share of X. Independently check all are at full budget exponent and the
    product realizes the AM–GM cap. Extent clipping is a separate restriction.
    """
    if factor is None or len({a.name for a in accesses}) != len(accesses):
        return ()
    constants = tile_constants(cover)
    if constants is None:
        return ()
    # Represent each side raised to a common power; incorporate X=factor*S.
    degree = lcm(*(p.denominator for c in constants for p in c.values()), *(e.denominator for e in cover.lengths))
    sides = tuple(PowerProduct(prod(Fraction(p) ** int(e * degree) for p, e in c.items()) *
                               factor ** int(length * degree), degree, (("S", length),))
                  for c, length in zip(constants, cover.lengths))
    for row, weight in zip(cover.incidence, cover.weights):
        if sum(e * bit for e, bit in zip(cover.lengths, row)) != 1:
            return ()
        if prod(side.radicand for side, bit in zip(sides, row) if bit) != (factor * weight / cover.exponent) ** degree:
            return ()
    cap = monomial_cap(cover.weights, "X")
    common = lcm(degree, cap.root)
    if (prod(side.radicand for side in sides) ** (common // degree)
            != cap.radicand ** (common // cap.root) * factor ** int(cover.exponent * common)):
        return ()
    return tuple(zip(axes, sides))


def analyze_symbolic(program: Program, *, dimensions: Mapping[str, str] | None = None, solver=None) -> SymbolicReport:
    """Derive exact symbolic volumes and a certified cap for a supported single statement.

    Program dimension aliases and optional caller aliases explicitly identify
    dimensions; equal concrete extents alone do not imply equality. Unshifted accesses to the same storage dimension do.
    Unsupported domains and version/group accounting retain reasons. The cap
    remains valid for an arbitrary subset of a supported ordered domain:
    its coordinate projections and the counting marks obey the same cover
    inequality as a rectangular domain. A ruled domain has no certified
    equality box here, because such a box may cross its boundary.
    Specialization presumes a legal declaration at the substituted extents.
    Reduction-free outputs are charged by the native phase model, which
    differs from SOAP's input-only reference for that class.

    >>> from deinsum import gemm
    >>> report = analyze_symbolic(gemm(2, 3, 4), dimensions={"i": "I", "j": "J", "k": "K"})
    >>> str(report.volumes[0].work), report.cover.weights
    ('I*J*K', (Fraction(1, 2), Fraction(1, 2), Fraction(1, 2)))
    >>> report.cap.enclosure({"X": 12}), report.finite_bound(8, budget=24).value
    ((Fraction(8, 1), Fraction(8, 1)), 26)
    """
    mapping = dimension_map(program, dimensions)
    mapped = dict(mapping)
    values = {symbol: program.extents[axis] for axis, symbol in mapping}
    volumes = []
    reasons = []
    for name, statement in program.statements.items():
        work = domain_volume(program, name, mapped)
        if work is None:
            reasons.append(f"{name}: symbolic domain count not derived for these bounds or extent relations")
        elif work.evaluate(values) != program.work_of(name):
            raise ValueError(f"symbolic work for {name} disagrees with the declaration")
        images = ()
        if not statement.bounds and not any(a.has_offsets for a in statement.accesses):
            images = tuple((a, Polynomial.monomial(tuple(mapped[axis] for axis in a.axes))) for a in statement.accesses)
        volumes.append(StatementVolume(name, work, images))
        if any(a.has_offsets for a in statement.accesses):
            reasons.append(f"{name}: translated access projections not derived")
        if program.updates_in_place(name) or program.same_statement_reads(name):
            reasons.append(f"{name}: in-place or same-statement version accounting not derived")
        if len(statement.operands) != 2:
            reasons.append(f"{name}: phase-count scope requires two operands")
    if len(volumes) != 1:
        reasons.append("joint phase accounting not derived")
    if reasons:
        return SymbolicReport(program, mapping, tuple(volumes), tuple(reasons))
    name, = program.statements
    statement = program.statement(name)
    cover = optimal_cover(program.incidence(name), solver=solver)
    if cover is None:
        return SymbolicReport(program, mapping, tuple(volumes), ("no fractional cover",))
    charges = tensor_weights(statement.accesses, cover.weights)
    cap = monomial_cap(tuple(w for _, w in charges), "X")
    factor, intensity = continuous_intensity(cap)
    term = SymbolicTerm(volumes[0].work, intensity.inverse())
    tile = () if statement.bounds else _box(cover, statement.accesses, program.axes[name], factor)
    return SymbolicReport(program, mapping, tuple(volumes), (), cover, cap, charges,
                          factor, intensity, term, tile)

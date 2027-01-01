"""Derive a symbolic SOAP work cap and continuous intensity with exact certificates.

Separate the projection inequality, minimization of its continuous envelope,
and finite I/O accounting. A matching expression is not a schedule.
"""

from dataclasses import dataclass
from fractions import Fraction
from math import lcm, prod
from typing import Mapping

from ._symbolic_domain import Polynomial, dimension_map, domain_volume
from .bounds import PhaseBound, phase_bound
from .covers import Cover, optimal_cover, rational_power, tensor_weights, tile_constants
from .model import Access, Program


@dataclass(frozen=True)
class PowerProduct:
    """Represent a positive monomial as root of a rational times rational powers.

    >>> f = PowerProduct(Fraction(1, 4), 2, (("S", Fraction(1, 2)),))
    >>> f.enclosure({"S": 16})
    (Fraction(2, 1), Fraction(2, 1))
    """

    radicand: Fraction
    root: int
    powers: tuple[tuple[str, Fraction], ...]

    def __post_init__(self):
        """Refuse nonpositive or inexact coefficients, or malformed powers."""
        if not isinstance(self.radicand, (int, Fraction)) or isinstance(self.radicand, bool) or self.radicand <= 0:
            raise ValueError("the radicand is a positive rational")
        if type(self.root) is not int or self.root < 1:
            raise ValueError("the root is a positive integer")
        if len({symbol for symbol, _ in self.powers}) != len(self.powers) or any(
            not isinstance(power, (int, Fraction)) or isinstance(power, bool) for _, power in self.powers
        ) or any(not isinstance(symbol, str) or not symbol.isidentifier() for symbol, _ in self.powers):
            raise ValueError("powers must be distinct symbols with exact rational exponents")
        object.__setattr__(self, "radicand", Fraction(self.radicand))
        object.__setattr__(self, "powers", tuple((symbol, Fraction(power)) for symbol, power in self.powers))

    def raised(self, values: Mapping[str, int | Fraction]) -> tuple[Fraction, int]:
        """Return an exact rational and degree whose root equals the specialized monomial."""
        degree = lcm(self.root, *(Fraction(power).denominator for _, power in self.powers))
        result = Fraction(self.radicand) ** (degree // self.root)
        for symbol, power in self.powers:
            value = values[symbol]
            if not isinstance(value, (int, Fraction)) or isinstance(value, bool) or value <= 0:
                raise ValueError("specialization requires positive rational values")
            result *= Fraction(value) ** int(power * degree)
        return result, degree

    def enclosure(self, values):
        """Enclose the specialized expression by rationals certified through integer powers."""
        rational, degree = self.raised(values)
        exact = PowerProduct(rational, degree, ()).rational_coefficient
        return (exact, exact) if exact is not None else rational_power(rational, Fraction(1, degree))

    def inverse(self):
        """Invert the monomial exactly."""
        return PowerProduct(1 / Fraction(self.radicand), self.root, tuple((s, -p) for s, p in self.powers))

    def equivalent(self, other: "PowerProduct") -> bool:
        """Compare monomials algebraically, without sampling any of their symbols."""
        powers = {s: p for s, p in self.powers if p}
        other_powers = {s: p for s, p in other.powers if p}
        return (powers == other_powers and
                Fraction(self.radicand) ** other.root == Fraction(other.radicand) ** self.root)

    @property
    def rational_coefficient(self) -> Fraction | None:
        """Return the exact coefficient when its numerator and denominator are perfect powers."""
        def root(value):
            """Find an exact integer root, or None."""
            low, high = 0, 1 << ((value.bit_length() + self.root - 1) // self.root)
            while low + 1 < high:
                middle = (low + high) // 2
                if middle ** self.root <= value:
                    low = middle
                else:
                    high = middle
            return low if low ** self.root == value else None

        numerator = root(Fraction(self.radicand).numerator)
        denominator = root(Fraction(self.radicand).denominator)
        return None if numerator is None or denominator is None else Fraction(numerator, denominator)

    def __str__(self):
        """Spell the exact root and powers."""
        rational = self.rational_coefficient
        coeff = str(rational) if rational is not None else f"({self.radicand})^(1/{self.root})"
        return "*".join(([coeff] if self.radicand != 1 else []) +
                        [s if p == 1 else f"{s}^({p})" for s, p in self.powers if p]) or "1"


@dataclass(frozen=True)
class SymbolicTerm:
    """Represent an exact domain polynomial times the inverse continuous intensity.

    This expression is not a finite traffic bound. Its highest-degree part
    is selected only when all problem dimensions scale together.
    """
    work: Polynomial
    inverse_intensity: PowerProduct

    @property
    def leading(self):
        """Return the highest-degree work term under common dimension scaling."""
        return SymbolicTerm(self.work.leading, self.inverse_intensity)

    def enclosure(self, values):
        """Specialize the work and coefficient without floating-point arithmetic."""
        work = self.work.evaluate({s: v for s, v in values.items() if s != "S"})
        low, high = self.inverse_intensity.enclosure(values)
        return min(work * low, work * high), max(work * low, work * high)

    def equivalent(self, other: "SymbolicTerm") -> bool:
        """Compare factored polynomials algebraically, including their radical coefficients."""
        p, q = dict(self.work.terms), dict(other.work.terms)
        if p.keys() != q.keys():
            return False
        if not p:
            return True
        first = next(iter(p))
        ratio = p[first] / q[first]
        if ratio <= 0 or any(p[powers] != ratio * q[powers] for powers in p):
            return False
        inverse = self.inverse_intensity
        scaled = PowerProduct(inverse.radicand * ratio ** inverse.root, inverse.root, inverse.powers)
        return scaled.equivalent(other.inverse_intensity)

    def __str__(self):
        """Spell the factored expression."""
        inverse = self.inverse_intensity
        coefficient = inverse.rational_coefficient
        if coefficient is not None:
            work = self.work * Polynomial.monomial(coefficient=coefficient)
            powers = PowerProduct(Fraction(1), 1, inverse.powers)
            return f"({work})*{powers}"
        return f"({self.work})*{inverse}"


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


def _cap(weights, symbol):
    """Derive C X^alpha using weighted AM–GM, keeping C to an exact integer power."""
    alpha = sum(weights, Fraction(0))
    degree = lcm(*(w.denominator for w in weights))
    radicand = prod((w / alpha) ** int(w * degree) for w in weights if w)
    return PowerProduct(radicand, degree, ((symbol, alpha),))


def _intensity(cap):
    """Minimize C X^alpha/(X-S) exactly on X>S>0."""
    alpha = cap.powers[0][1]
    if alpha == 1:
        return None, PowerProduct(cap.radicand, cap.root, ())
    # The derivative has the sign of (alpha-1) X - alpha S.
    factor = alpha / (alpha - 1)
    power = cap.radicand * factor ** int(alpha * cap.root) * (alpha - 1) ** cap.root
    return factor, PowerProduct(power, cap.root, (("S", alpha - 1),))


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
    cap = _cap(cover.weights, "X")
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
    cap = _cap(tuple(w for _, w in charges), "X")
    factor, intensity = _intensity(cap)
    term = SymbolicTerm(volumes[0].work, intensity.inverse())
    tile = () if statement.bounds else _box(cover, statement.accesses, program.axes[name], factor)
    return SymbolicReport(program, mapping, tuple(volumes), (), cover, cap, charges,
                          factor, intensity, term, tile)

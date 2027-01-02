"""Derive and specialize a family of certified extent-weighted SOAP caps.

Each cap is a projection inequality on an arbitrary set of updates, not a
claim about an attaining clipped tile. Keep symbolic comparisons rather than
choose active regimes on a sample shape.
"""

from dataclasses import dataclass
from fractions import Fraction
from math import lcm

from .bounds import PhaseBound, UnsupportedProof, phase_bound
from .covers import Cover, MonomialWorkCap, tensor_weights
from .model import Program
from .solvers import extent_vertices
from ._phase_algebra import PowerProduct, SymbolicTerm, continuous_intensity, monomial_cap
from .symbolic import SymbolicReport, analyze_symbolic


def _multiply(left: PowerProduct, right: PowerProduct) -> PowerProduct:
    """Multiply monomials, combining repeated dimension symbols."""
    degree = lcm(left.root, right.root)
    powers = dict(left.powers)
    for symbol, power in right.powers:
        powers[symbol] = powers.get(symbol, Fraction(0)) + power
    return PowerProduct(left.radicand ** (degree // left.root) * right.radicand ** (degree // right.root),
                        degree, tuple((s, p) for s, p in powers.items() if p))


def _raise(term: PowerProduct, power: Fraction) -> PowerProduct:
    """Raise a positive monomial to a rational power exactly."""
    return PowerProduct(term.radicand ** power.numerator, term.root * power.denominator,
                        tuple((s, p * power) for s, p in term.powers if p * power))


@dataclass(frozen=True)
class Inequality:
    """Represent a symbolic regime condition left <= right, including ties."""
    left: PowerProduct
    right: PowerProduct

    def holds(self, values) -> bool:
        """Test the condition with exact rational-power comparison."""
        left, dl = self.left.raised(values)
        right, dr = self.right.raised(values)
        return left ** dr <= right ** dl

    def __str__(self):
        """Display the symbolic inequality."""
        return f"{self.left} <= {self.right}"


@dataclass(frozen=True)
class ExtentCap:
    """Record a cover with virtual singleton rows and its budget coefficient."""
    cover: Cover
    charges: tuple[tuple[str, Fraction], ...]
    extents: tuple[tuple[str, Fraction], ...]
    coefficient: PowerProduct
    exponent: Fraction

    @property
    def cap(self) -> PowerProduct:
        """Return C(N) X**alpha."""
        return _multiply(self.coefficient, PowerProduct(Fraction(1), 1, (("X", self.exponent),)))

    @property
    def budget_factor(self) -> Fraction | None:
        """Return stationary X/S, or None for a linear limiting branch."""
        return self.exponent / (self.exponent - 1) if self.exponent > 1 else None

    @property
    def intensity(self) -> PowerProduct | None:
        """Return the unsaturated continuous intensity, excluding constant caps."""
        if not self.exponent:
            return None
        # Evaluate the X-dependent envelope separately from the extent coefficient.
        _, intensity = continuous_intensity(PowerProduct(self.coefficient.radicand, self.coefficient.root,
                                               (("X", self.exponent),)))
        return PowerProduct(intensity.radicand, intensity.root, self.coefficient.powers + intensity.powers)

    def specialize(self, values) -> MonomialWorkCap:
        """Convert the symbolic cap to the exact finite phase optimizer's format."""
        rational, degree = self.coefficient.raised(values)
        common = lcm(degree, self.exponent.denominator)
        return MonomialWorkCap(rational ** (common // degree), common, self.exponent)

    def switch(self, other: "ExtentCap") -> PowerProduct | None:
        """Derive the crossover X of two unequal-exponent caps; otherwise compare coefficients."""
        delta = self.exponent - other.exponent
        return _raise(_multiply(other.coefficient, self.coefficient.inverse()), 1 / delta) if delta else None


def _derive(report: SymbolicReport, weights, proposer: str) -> ExtentCap:
    """Check an augmented cover and derive its exact grouped coefficient."""
    name, = report.program.statements
    axes = report.program.axes[name]
    accesses = report.program.statement(name).accesses
    incidence = report.program.incidence(name)
    augmented = incidence + tuple(tuple(int(i == j) for j in range(len(axes))) for i in range(len(axes)))
    cover = Cover.certify(augmented, (Fraction(1),) * len(axes), weights, None, proposer)
    charges = tensor_weights(accesses, cover.weights[:len(accesses)])
    extents = tuple(zip(axes, cover.weights[len(accesses):]))
    alpha = sum((w for _, w in charges), Fraction(0))
    if alpha and alpha < 1:
        raise ValueError("the finite optimizer requires a constant or at least linear budget exponent")
    base = monomial_cap(tuple(w for _, w in charges), "X") if alpha else PowerProduct(Fraction(1), 1, ())
    coefficient = PowerProduct(base.radicand, base.root, ())
    symbols = dict(report.dimensions)
    for axis, weight in extents:
        coefficient = _multiply(coefficient, PowerProduct(Fraction(1), 1, ((symbols[axis], weight),)))
    return ExtentCap(cover, charges, extents, coefficient, alpha)


@dataclass(frozen=True)
class ExtentBound:
    """Pair an ordinary finite phase count with its augmented cover witness."""
    phase: PhaseBound
    witness: ExtentCap

    @property
    def value(self) -> int:
        """Return the certified lower bound in words."""
        return self.phase.value


@dataclass(frozen=True)
class ExtentEnvelope:
    """Keep the pointwise minimum of projection caps and the exact domain volume.

    >>> from deinsum import gemm
    >>> e = analyze_extents(gemm(100, 100, 4))
    >>> [str(c.intensity) for c in e.active_intensities(324)]
    ['k']
    >>> e.cap_at(100)
    192
    """
    report: SymbolicReport
    caps: tuple[ExtentCap, ...]

    def cap_conditions(self, candidate: ExtentCap) -> tuple[Inequality, ...]:
        """Record all symbolic monomial comparisons for this budget regime.

        Saturation by the full domain volume is separate (it can be a polynomial).
        """
        return tuple(Inequality(candidate.cap, other.cap) for other in self.caps if other != candidate)

    def intensity_conditions(self, candidate: ExtentCap) -> tuple[Inequality, ...]:
        """Record the unsaturated intensity branch's symbolic dominance conditions."""
        if candidate.intensity is None:
            raise ValueError("constant caps have no unsaturated intensity")
        return tuple(Inequality(candidate.intensity, other.intensity) for other in self.caps
                     if other != candidate and other.intensity is not None)

    def active_intensities(self, capacity: int) -> tuple[ExtentCap, ...]:
        """Select all tied unsaturated intensity branches at the declared shape."""
        self.report._phase_cover(capacity)
        values = dict(self.report.values, S=capacity)
        return tuple(c for c in self.caps if c.intensity is not None
                     and all(condition.holds(values) for condition in self.intensity_conditions(c)))

    def term(self, candidate: ExtentCap) -> SymbolicTerm:
        """Return work divided by a branch's unsaturated intensity, not a finite bound."""
        if candidate.intensity is None:
            raise ValueError("constant caps have no unsaturated intensity")
        return SymbolicTerm(self.report.volumes[0].work, candidate.intensity.inverse())

    def cap_at(self, budget: int) -> int:
        """Evaluate the exact floor of the envelope including full-domain saturation."""
        if type(budget) is not int or budget < 1:
            raise ValueError("budget must be a positive integer")
        values = self.report.values
        return min(self.report.program.work, *(c.specialize(values).floor(budget) for c in self.caps if c.exponent))

    def finite_bound(self, capacity: int, *, budget: int | None = None) -> ExtentBound:
        """Maximize the finite phase term over the entire certified cap family.

        Max over budgets commutes with max over independent caps. Saturation
        at total work gives zero full phases, and cannot improve the bound.
        Recheck every witness before use; no synthetic singleton consumes a
        memory-budget word. The native phase count retains its stop proof.
        """
        self.report._phase_cover(capacity)
        values = self.report.values
        best = None
        for candidate in self.caps:
            checked = _derive(self.report, candidate.cover.weights, candidate.cover.proposer)
            if checked != candidate:
                raise ValueError("extent cap does not match its augmented cover")
            if not candidate.exponent:
                continue
            count = phase_bound(capacity, self.report.program.work, (candidate.specialize(values),),
                                floor=self.report.program.compulsory, budget=budget)
            if best is None or count.term > best.phase.term:
                best = ExtentBound(count, candidate)
        if best is None:
            raise ValueError("no nonconstant cap")
        return best


def analyze_extents(program: Program, *, dimensions=None, solver=None) -> ExtentEnvelope:
    """Construct a certified extent envelope without kernel-specific rules.

    Enumerate all minimal augmented-cover vertices plus the native optimal
    cover. The family is not asserted to optimize AM–GM over all real covers.
    """
    report = analyze_symbolic(program, dimensions=dimensions, solver=solver)
    if report.cover is None:
        raise UnsupportedProof("no extent envelope: " + "; ".join(report.reasons))
    native = report.cover.weights + (Fraction(0),) * len(report.cover.powers)
    weights = (native,) + tuple(w for w in extent_vertices(report.cover.incidence) if w != native)
    caps = tuple(_derive(report, w, "native cover" if w == native else "extent vertices") for w in weights)
    return ExtentEnvelope(report, caps)

"""Certify a boundary-corrected entry bound for one-dimensional stencil sweeps.

Count incoming *versions*, not physical addresses touched or repeated
boundary reads. The centre dependence bounds the spatial support of a
phase; remove its boundary-connected components before applying the
translated-image inequality to successive time rows.
"""

from dataclasses import dataclass
from fractions import Fraction

from ._symbolic_domain import dimension_map
from .bounds import EVERY_TRACE, STATED, PhaseBound, Stop, UnsupportedProof
from .sweep_memory import sweep_memory
from .sweeps import RepeatedAssignments, SweepPoint
from ._phase_algebra import PowerProduct, SymbolicTerm, continuous_intensity


@dataclass(frozen=True)
class SpaceTimeBound:
    """Record the counted bulk domain and its finite phase bound.

    The entire program has the compulsory floor; only updates outside the
    excluded strips are charged by the capacity term.
    """
    bulk_width: int
    bulk_work: int
    count: PhaseBound


@dataclass(frozen=True)
class SpaceTimeCertificate:
    """Describe the checked stencil geometry and its continuous reference.

    The proof applies to distinct vertices in a phase even if a vertex is
    recomputed. It does not require a rectangular phase or a particular
    legal schedule. The continuous term ignores boundary and last-phase
    corrections; use finite_bound for an actual shape.
    """
    program: RepeatedAssignments
    width: int
    offsets: tuple[int, ...]

    def __post_init__(self):
        """Recheck the proof geometry even when constructing a certificate directly."""
        if (self.width, self.offsets) != _geometry(self.program):
            raise ValueError("the certificate geometry does not match the declaration")

    @property
    def radius(self) -> int:
        """Return the greatest spatial predecessor displacement."""
        return max(map(abs, self.offsets))

    @property
    def expansion(self) -> int:
        """Return the minimum additive expansion of a nonempty input image."""
        return len(self.offsets) - 1

    @property
    def cap(self) -> PowerProduct:
        """Majorize the discrete row sum by its triangular integral."""
        return PowerProduct(Fraction(1, 2*self.expansion), 1, (("X", Fraction(2)),))

    @property
    def budget_factor(self) -> Fraction:
        """Return the stationary phase budget as a multiple of capacity."""
        return continuous_intensity(self.cap)[0]

    @property
    def intensity(self) -> PowerProduct:
        """Return the continuous bulk intensity of this envelope."""
        return continuous_intensity(self.cap)[1]

    @property
    def term(self) -> SymbolicTerm:
        """Return work divided by continuous intensity, before boundary corrections."""
        return SymbolicTerm(self.program.symbolic_work(), self.intensity.inverse())

    def phase_cap(self, budget: int) -> int:
        """Sum positive X-d*k over nonempty time rows, without expanding time.

        Here d is the number of distinct offsets minus one. This is a cap
        on bulk updates, not on all updates in a boundary-touching phase.
        """
        if type(budget) is not int or budget < 1:
            raise ValueError("budget must be a positive integer")
        rows = (budget - 1) // self.expansion
        return rows * budget - self.expansion * rows * (rows + 1) // 2

    def bulk_width(self, budget: int) -> int:
        """Exclude the strips that a boundary-connected phase can reach."""
        if type(budget) is not int or budget < 1:
            raise ValueError("budget must be a positive integer")
        return max(0, self.width - 2*self.radius*budget)

    def finite_bound(self, capacity: int, *, budget: int | None = None) -> SpaceTimeBound:
        """Count full phases at the requested X, or at the continuous choice 2S.

        The default is a proved feasible budget choice, not a claim that
        the discrete bound is globally strongest. All quantities are exact.
        The compulsory floor is valid independently of this choice.

        >>> from deinsum import jacobi1d
        >>> proof = analyze_space_time(jacobi1d(102, 100))
        >>> b = proof.finite_bound(10)
        >>> (b.bulk_width, b.bulk_work, b.count.budget, b.count.cap, b.count.value)
        (60, 12000, 20, 90, 1330)
        """
        if type(capacity) is not int or capacity < 1:
            raise ValueError("capacity must be a positive integer")
        x = int(self.budget_factor * capacity) if budget is None else budget
        if type(x) is not int or x <= capacity:
            raise ValueError("budget must be an integer greater than capacity")
        if x <= self.expansion:
            raise ValueError("budget is too small for the translated input cap")
        width = self.bulk_width(x)
        work = self.program.sweep_count * width
        cap = self.phase_cap(x)
        full = max(0, (work - 1) // cap)
        reads, writes, _ = sweep_memory(self.program).specialize()
        floor = reads + writes
        value = max(floor, (x-capacity)*full)
        count = PhaseBound(value, capacity, x, cap, full, floor, 0, EVERY_TRACE,
                           work-cap*full, stop=Stop(STATED, 1, x))
        return SpaceTimeBound(width, work, count)

    def bulk_points(self, points, budget: int) -> frozenset[SweepPoint]:
        """Select updates outside the excluded boundary strips for a tiny phase."""
        self.bulk_width(budget)  # Validate the budget.
        margin = self.radius * budget
        return frozenset(p for p in points if margin <= p.point.indices[0] < self.width-margin)


def analyze_space_time(program: RepeatedAssignments) -> SpaceTimeCertificate:
    """Recognize periodic 1D immediate-predecessor stencils from declarations.

    Require the same rectangular interior coordinates and fixed translated
    predecessor offsets (including zero) on every sweep. Every input
    access names the preceding sweep's output buffer, and the last output
    is requested, so the centre dependence makes every point mandatory.
    No kernel names, expected table terms or finite samples are used.

    >>> from deinsum import jacobi1d
    >>> proof = analyze_space_time(jacobi1d(40, 100))
    >>> proof.offsets, proof.budget_factor, str(proof.intensity), str(proof.term)
    ((-1, 0, 1), Fraction(2, 1), 'S', '(2*M*T)*S^(-1)')
    """
    width, offsets = _geometry(program)
    return SpaceTimeCertificate(program, width, offsets)


def _geometry(program: RepeatedAssignments):
    """Check fixed immediate-predecessor geometry for the certificate."""
    if not isinstance(program, RepeatedAssignments):
        raise ValueError("a space-time certificate requires repeated assignments")
    names = tuple(next(iter(p.statements)) for p in program.period)
    if names[-1] not in program.outputs:
        raise UnsupportedProof("the last sweep's output must be requested")
    geometry = None
    for step, p in enumerate(program.period):
        s = p.statement(names[step])
        axis = s.output.axes
        if len(axis) != 1 or s.bounds or set(p.extents) != {axis}:
            raise UnsupportedProof("each sweep must have a rectangular one-dimensional domain")
        if any(a.name != names[step-1] or a.axes != axis for a in s.operands):
            raise UnsupportedProof("every read must be a translation of the preceding output")
        offsets = tuple(sorted({a.offsets[0] - s.output.offsets[0] for a in s.operands}))
        if len(offsets) < 2 or 0 not in offsets:
            raise UnsupportedProof("the stencil requires a centre dependence and a nonzero translation")
        candidate = (p.extents[axis], s.output.offsets[0], offsets, dict(dimension_map(p, None))[axis])
        if geometry is None:
            geometry = candidate
        if geometry != candidate:
            raise UnsupportedProof("the stencil geometry must remain fixed across sweeps")
    width, _, offsets, _ = geometry
    return width, offsets


def incoming_versions(program: RepeatedAssignments, points) -> frozenset:
    """Count distinct external sources of a set of updates, including fixed inputs.

    A version made somewhere in the set need not be charged as external;
    a fixed boundary word is charged only once. This operation is intended
    for inspecting small phases, not for deriving large-instance bounds.
    """
    phase = frozenset(points)
    return frozenset(source for p in phase for source in program.sources(p) if source not in phase)

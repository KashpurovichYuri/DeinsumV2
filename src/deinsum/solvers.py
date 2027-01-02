"""Answer the cover problem at the solver seam: exactly by default, through SciPy's HiGHS on request (research note 5, Part A).

A *cover proposer* receives the incidence matrix ``E``, one row per access and
one column per axis, and the work powers ``h``, and returns rational weights
``w`` per access and budget exponents ``e`` per axis, or ``None`` when no
cover exists. The package admits a pair only through the exact check in
``covers.py``: nothing here is trusted, and another tool lands by
implementing the same single method, ``propose``. This is the only module
that may import a non-standard package, and it does so lazily.

>>> gemm = ((1, 0, 1), (0, 1, 1), (1, 1, 0))
>>> name, proposer = cover_proposer(None)
>>> (name, proposer.propose(gemm, (Fraction(1),) * 3))
('vertex enumeration', ([Fraction(1, 2), Fraction(1, 2), Fraction(1, 2)], [Fraction(1, 2), Fraction(1, 2), Fraction(1, 2)]))
>>> four_terms = ((1, 1, 0, 0), (0, 0, 1, 1), (1, 0, 1, 0), (0, 1, 0, 1))
>>> cover_proposer(None)[1].propose(four_terms, (Fraction(1),) * 4)  # The centroid of the two optimal vertices.
([Fraction(1, 2), Fraction(1, 2), Fraction(1, 2), Fraction(1, 2)], [Fraction(1, 2), Fraction(1, 2), Fraction(1, 2), Fraction(1, 2)])
"""

from collections.abc import Sequence
from fractions import Fraction
from functools import cache
from itertools import combinations
from typing import Protocol

ONE = Fraction(1)


class CoverProposer(Protocol):
    """Name the two members a cover proposer implements: a ``name`` for the certificate and ``propose``, which answers an incidence and work powers or returns ``None`` without a cover.

    The incidence has one row per access and one column per axis; the answer
    gives one rational weight per access and one budget exponent per axis.
    Whatever a proposer answers is admitted only by the exact check.

    >>> from fractions import Fraction
    >>> from deinsum import optimal_cover
    >>> class Halves:
    ...     name = "halves"
    ...     def propose(self, incidence, powers):
    ...         return [Fraction(1, 2)] * len(incidence), [Fraction(1, 2)] * len(powers)
    >>> cover = optimal_cover(((1, 0, 1), (0, 1, 1), (1, 1, 0)), solver=Halves())
    >>> (cover.weights, cover.exponent, cover.optimal, cover.proposer)
    ((Fraction(1, 2), Fraction(1, 2), Fraction(1, 2)), Fraction(3, 2), True, 'halves')
    """

    name: str

    def propose(self, incidence: Sequence[Sequence[int]], powers: Sequence[Fraction]) -> tuple[Sequence[Fraction], Sequence[Fraction]] | None:
        """Return rational weights per access and budget exponents per axis."""
        ...


class VertexProposer:
    """Enumerate the vertices of the cover problem and of its dual exactly, and keep the centroid of each optimal set.

    A linear program over a pointed polyhedron attains its optimum at a
    vertex, where as many linearly independent constraints are tight as there
    are variables; so solving every choice of that many constraints and
    keeping the feasible points is complete. The primal optimum and the dual
    optimum must agree, which is checked rather than assumed. The result is
    the centroid of the optimal vertices in distinct incidence columns,
    lifted uniformly onto equally weighted coordinates; a rational cover of optimal weight;
    it is not claimed to be the tightest such cover. An answer is kept by
    instance, as upstream keeps replies by request string; the exact check
    still decides on every use.

    >>> VertexProposer().propose(((1, 0, 1), (0, 1, 1), (1, 1, 0)), (ONE, ONE, ONE))
    ([Fraction(1, 2), Fraction(1, 2), Fraction(1, 2)], [Fraction(1, 2), Fraction(1, 2), Fraction(1, 2)])
    """

    name = "vertex enumeration"

    def propose(self, incidence: Sequence[Sequence[int]], powers: Sequence[Fraction]) -> tuple[list[Fraction], list[Fraction]] | None:
        """Return the optimal weights and budget exponents, or ``None`` when an axis appears in no access."""
        return _enumerate(tuple(tuple(row) for row in incidence), tuple(powers))


class HighsProposer:
    """Ask SciPy's HiGHS for the cover and take the negated inequality marginals for the tile.

    SciPy sits behind the optional extra ``solver`` of the package and is
    imported only here. One call solves the cover problem; its solution is
    the cover and the negated marginals of the cover inequalities are the
    budget exponents of the dual. Both are rationalized with a denominator of
    at most a million, so floats such as ``0.6666666666666666`` and ``-0.0``
    give ``2/3`` and ``0``. A wrong rationalization is refused by the exact
    check, never repaired or used.
    """

    name = "SciPy HiGHS"

    def propose(self, incidence: Sequence[Sequence[int]], powers: Sequence[Fraction]) -> tuple[list[Fraction], list[Fraction]] | None:
        """Return HiGHS's cover and tile as rationals, or ``None`` when no cover exists; the answer is kept by instance."""
        return _highs(tuple(tuple(row) for row in incidence), tuple(powers))


@cache
def _highs(incidence: tuple[tuple[int, ...], ...], powers: tuple[Fraction, ...]) -> tuple[list[Fraction], list[Fraction]] | None:
    """Make the one HiGHS call for an instance and rationalize its cover and its negated inequality marginals."""
    try:
        from scipy.optimize import linprog
    except ImportError as error:
        raise ImportError("the HiGHS proposer needs the optional extra of the package: python -m pip install 'deinsum[solver]'") from error
    rows, columns = len(incidence), len(powers)
    result = linprog([1] * rows, A_ub=[[-incidence[m][a] for m in range(rows)] for a in range(columns)],
                     b_ub=[-power for power in powers], bounds=(0, None), method="highs")
    if result.status == 2:
        return None
    if not result.success:
        raise ValueError(f"HiGHS did not solve the cover problem: {result.message}")
    weights = [Fraction(float(value)).limit_denominator(10**6) for value in result.x]
    lengths = [Fraction(float(-value)).limit_denominator(10**6) for value in result.ineqlin.marginals]
    return weights, lengths


PROPOSERS = {"vertices": VertexProposer(), "highs": HighsProposer()}


def cover_proposer(solver) -> tuple[str, CoverProposer]:
    """Resolve the ``solver`` argument into the proposer that answers and its name.

    ``None`` is the default, ``"vertices"``; a string names a registered
    proposer, ``"vertices"`` or ``"highs"``, each a single object whose answers
    are kept; any other object is used as a proposer when it has the one
    method ``propose``, and is named by its ``name`` attribute or its class.
    The name is what a certificate records.

    >>> cover_proposer("highs")[0]
    'SciPy HiGHS'
    >>> cover_proposer("unknown")
    Traceback (most recent call last):
        ...
    ValueError: unknown cover proposer 'unknown'; the registered proposers are ('vertices', 'highs'), or pass an object with propose(incidence, powers)
    """
    if solver is None or isinstance(solver, str):
        key = "vertices" if solver is None else solver
        if key not in PROPOSERS:
            raise ValueError(f"unknown cover proposer {solver!r}; the registered proposers are {tuple(PROPOSERS)}, "
                             "or pass an object with propose(incidence, powers)")
        return PROPOSERS[key].name, PROPOSERS[key]
    if not callable(getattr(solver, "propose", None)):
        raise ValueError(f"a cover proposer answers propose(incidence, powers); {solver!r} does not")
    return getattr(solver, "name", type(solver).__name__), solver


@cache
def _enumerate(incidence: tuple[tuple[int, ...], ...], powers: tuple[Fraction, ...]) -> tuple[list[Fraction], list[Fraction]] | None:
    """Return the centroid of the optimal primal vertices and of the optimal dual vertices, or ``None``."""
    rows, columns = len(incidence), len(powers)
    if not columns:
        return [Fraction(0)] * rows, []
    if any(all(incidence[m][a] == 0 for m in range(rows)) and powers[a] > 0 for a in range(columns)):
        return None  # An axis that no access depends on cannot be covered.
    # Identical columns describe identical cover constraints, regardless
    # of the number of original coordinates. Keep the largest power
    # per class and lift its total dual exponent back onto the original
    # axes with that power. The exact public checker still sees every axis.
    groups = {}
    for a in range(columns):
        groups.setdefault(tuple(row[a] for row in incidence),[]).append(a)
    if len(groups)<columns:
        compressed=tuple(tuple(column[m] for column in groups) for m in range(rows))
        targets=tuple(max(powers[a] for a in axes) for axes in groups.values())
        proposal=_enumerate(compressed,targets)
        if proposal is None:
            return None
        weights,total=proposal
        lengths=[Fraction(0)]*columns
        for axes,target,e in zip(groups.values(),targets,total,strict=True):
            largest=tuple(a for a in axes if powers[a]==target)
            for a in largest:
                lengths[a]=e/len(largest)
        return list(weights),lengths
    # Primal: min sum w subject to E^T w >= h and w >= 0, as rows -E^T w <= -h.
    primal = _basic([tuple(-incidence[m][a] for m in range(rows)) for a in range(columns)], [-h for h in powers])
    if not primal:
        return None
    dual = _basic([tuple(row) for row in incidence], [ONE] * rows)
    best = min(sum(point) for point in primal)
    if max(sum(e * h for e, h in zip(point, powers)) for point in dual) != best:
        raise ValueError(f"the enumerated primal optimum {best} and dual optimum disagree")
    weights = _centroid([point for point in primal if sum(point) == best])
    lengths = _centroid([point for point in dual if sum(e * h for e, h in zip(point, powers)) == best])
    return weights, lengths


def _basic(rows: Sequence[Sequence[int]], limits: Sequence[Fraction]) -> list[tuple[Fraction, ...]]:
    """List the basic feasible solutions of ``row · x <= limit`` with ``x >= 0``, one per independent tight set."""
    width = len(rows[0])
    # Nonnegativity is -x_m <= 0; taken tight it pins x_m to zero.
    constraints = [(tuple(Fraction(x) for x in row), Fraction(limit)) for row, limit in zip(rows, limits, strict=True)]
    constraints += [(tuple(Fraction(-int(i == m)) for i in range(width)), Fraction(0)) for m in range(width)]
    found = set()
    for chosen in combinations(range(len(constraints)), width):
        point = solve_exact([constraints[i][0] for i in chosen], [constraints[i][1] for i in chosen])
        if point is not None and all(sum(x * a for x, a in zip(point, row)) <= limit for row, limit in constraints):
            found.add(point)
    return [tuple(point) for point in sorted(found)]


def solve_exact(rows: Sequence[Sequence[Fraction]], values: Sequence[Fraction]) -> tuple[Fraction, ...] | None:
    """Solve a square rational system exactly, or return ``None`` when it is singular.

    >>> solve_exact(((1, 1), (1, -1)), (3, 1))
    (Fraction(2, 1), Fraction(1, 1))
    >>> solve_exact(((1, 1), (2, 2)), (3, 1)) is None
    True
    """
    width = len(values)
    rows = [[Fraction(x) for x in row] + [Fraction(value)] for row, value in zip(rows, values, strict=True)]
    for column in range(width):
        pivot = next((r for r in range(column, width) if rows[r][column] != 0), None)
        if pivot is None:
            return None
        rows[column], rows[pivot] = rows[pivot], rows[column]
        scale = rows[column][column]
        rows[column] = [x / scale for x in rows[column]]
        for r in range(width):
            if r != column and rows[r][column] != 0:
                factor = rows[r][column]
                rows[r] = [x - factor * y for x, y in zip(rows[r], rows[column])]
    return tuple(row[width] for row in rows)


def _centroid(points: Sequence[tuple[Fraction, ...]]) -> list[Fraction]:
    """Average equally the points of one optimal set."""
    count = len(points)
    return [sum((point[a] for point in points), Fraction(0)) / count for a in range(len(points[0]))]


@cache
def extent_vertices(incidence: tuple[tuple[int, ...], ...]) -> tuple[tuple[Fraction, ...], ...]:
    """Enumerate minimal augmented-cover vertices using exact active sets.

    For access weights w, singleton weights are p[a]=max(0,1-E[:,a]·w).
    The graph is piecewise affine, with breakpoints E[:,a]·w=1 and
    w[m]=0. Enumerate their independent intersections in w-space, rather
    than adding one expensive LP variable per axis. This does not optimize
    the nonlinear AM–GM coefficient over a continuous face.
    """
    rows, axes = len(incidence), len(incidence[0])
    equations = [(tuple(int(i == m) for i in range(rows)), 0) for m in range(rows)]
    equations += [(tuple(row[a] for row in incidence), 1) for a in range(axes)]
    equations = tuple(dict.fromkeys(equations))  # Identical coordinate constraints.
    found = set()
    for chosen in combinations(equations, rows):
        point = solve_exact([row for row, _ in chosen], [rhs for _, rhs in chosen])
        if point is not None and all(w >= 0 for w in point):
            residual = tuple(max(Fraction(0), ONE - sum(w * row[a] for w, row in zip(point, incidence)))
                             for a in range(axes))
            found.add(point + residual)
    return tuple(sorted(found))

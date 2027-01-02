"""Derive compulsory words and an all-retained capacity for rectangular 1D sweeps.

Split each physical buffer at the affine endpoints of its access intervals.
All addresses in a cell have the same read/write roles in the ordered period.
The endpoint order gives the symbolic regime in which the formulas hold.
"""

from dataclasses import dataclass

from ._symbolic_domain import Polynomial, dimension_map
from .sweeps import RepeatedAssignments
from .bounds import UnsupportedProof


@dataclass(frozen=True)
class Endpoint:
    """Represent a constant or a dimension symbol plus an integer offset."""
    symbol: str
    offset: int

    @property
    def expression(self) -> Polynomial:
        """Spell the endpoint as an exact polynomial."""
        return (Polynomial.monomial((self.symbol,)) if self.symbol else Polynomial.monomial(coefficient=0)
                ) + Polynomial.monomial(coefficient=self.offset)


@dataclass(frozen=True)
class SweepMemory:
    """Record a piecewise symbolic compulsory floor and retained storage size.

    Initial reads count distinct original words used before their first
    overwrite. Final writes count only modified words of required outputs.
    Resident counts distinct words touched; retaining all attains the floor
    in the ordered source execution if it fits. Nothing here counts an
    intermediate write/read just because a local sweep ends.
    """
    reads: Polynomial
    writes: Polynomial
    resident: Polynomial
    conditions: tuple[tuple[Endpoint, Endpoint], ...]
    values: tuple[tuple[str, int], ...]

    @property
    def traffic(self) -> Polynomial:
        """Return the compulsory read-plus-write polynomial."""
        return self.reads + self.writes

    def specialize(self, values=None) -> tuple[int, int, int]:
        """Return exact read, write and resident counts within this endpoint-order regime."""
        values = dict(self.values) if values is None else values
        if any(a.expression.evaluate(values) > b.expression.evaluate(values) for a, b in self.conditions):
            raise ValueError("specialization changes the endpoint order; reanalyze the declaration")
        result = tuple(p.evaluate(values) for p in (self.reads, self.writes, self.resident))
        if any(v < 0 or v.denominator != 1 for v in result):
            raise ValueError("specialization does not give valid word counts")
        return tuple(int(v) for v in result)


def sweep_memory(program: RepeatedAssignments) -> SweepMemory:
    """Derive the symbolic word counts without visiting points or repetitions.

    Support rectangular one-dimensional accesses in the repeated-assignment
    model. The resulting inequalities assume the substituted declaration
    remains legal, including its physical shapes and dimension equalities.

    >>> from deinsum import jacobi1d
    >>> profile = sweep_memory(jacobi1d(5, 1000))
    >>> str(profile.traffic), profile.specialize()
    ('2*M + 4', (7, 3, 10))
    """
    uses = {}
    values = {}
    for step, p in enumerate(program.period):
        name, = p.statements
        statement = p.statement(name)
        mapping = dict(dimension_map(p, None))
        if statement.bounds or any(len(a.axes) != 1 for a in statement.accesses):
            raise UnsupportedProof("the interval ledger requires rectangular one-dimensional accesses")
        for axis, symbol in mapping.items():
            if values.setdefault(symbol, p.extents[axis]) != p.extents[axis]:
                raise UnsupportedProof("a dimension symbol must retain its extent across sweeps")
        for access in statement.accesses:
            start = Endpoint("", access.offsets[0])
            end = Endpoint(mapping[access.axes], access.offsets[0])
            uses.setdefault(access.name, []).append((step, access == statement.output, start, end))
    zero = Polynomial.monomial(coefficient=0)
    reads = writes = resident = zero
    conditions = []
    for name, intervals in uses.items():
        endpoints = sorted({e for _, _, a, b in intervals for e in (a, b)},
                           key=lambda e: (e.expression.evaluate(values), e.symbol, e.offset))
        order = {e: i for i, e in enumerate(endpoints)}
        for i, (a, b) in enumerate(zip(endpoints, endpoints[1:])):
            conditions.append((a, b))
            roles = [(step, writing) for step, writing, lo, hi in intervals if order[lo] <= i < order[hi]]
            if not roles:
                continue
            length = b.expression + Polynomial.monomial(coefficient=-1) * a.expression
            resident += length
            if not min(roles)[1]:
                reads += length  # The first use of this cell is an original input.
            if name in program.outputs and any(writing for _, writing in roles):
                writes += length
    return SweepMemory(reads, writes, resident, tuple(conditions), tuple(values.items()))

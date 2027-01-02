"""Derive integer tile hints from certified analysis, without choosing schedules.

A phase equality box concerns an address budget X, not fast residency S.
This layer specializes and clips geometry only. The schedule planner
can stream, cut, reduce or ignore these hints.
"""

from dataclasses import dataclass

from ._phase_algebra import PowerProduct, continuous_intensity, monomial_cap
from ._group_proofs import GroupCertificate
from .model import Program
from .ordered import OrderedProgram
from .proofs import ProofCandidate, ProofSelection
from .symbolic import SymbolicReport, _box
from .vertex_projections import VertexProjectionCertificate


@dataclass(frozen=True)
class TileSeed:
    """Record clipped integer equality geometry and its proof provenance.

    Reduction sides are hints, not a change to the declared reduction
    order. No memory-fit or attainment claim belongs to this record.
    """

    source: ProofCandidate
    sides: tuple[tuple[str, int], ...]
    reduction_axes: tuple[str, ...]
    extent_adjustments: tuple[str, ...]

    @property
    def statement(self) -> str:
        """Name the single statement whose geometry the seed describes."""
        return self.source.statements[0]

    @property
    def free_sides(self) -> tuple[tuple[str, int], ...]:
        """Return sides usable as a hint for a streamed output box."""
        return tuple((a,n) for a,n in self.sides if a not in self.reduction_axes)


def _clipped_floor(length: PowerProduct, capacity: int, extent: int) -> int:
    """Floor a positive radical exactly, clamped to [1, extent]."""
    power, degree = length.raised({"S": capacity})
    low, high = 1, extent
    while low < high:
        middle = (low + high + 1) // 2
        if middle**degree <= power:
            low = middle
        else:
            high = middle - 1
    return low


def propose_tile_seeds(selection: ProofSelection, *, compute_once: bool = False) -> tuple[TileSeed, ...]:
    """Specialize the available applicable equality boxes as geometric hints.

    Inspect all applicable candidates, not merely the selected strongest
    finite count. Skip proof rules without an explicit equality shape.
    Recognize explicit symbolic boxes and certified single-statement
    covers in a group or ordered report. Only unruled coordinate boxes
    with distinct storage roles are eligible. Empty results mean no
    supported seed, not scheduling infeasibility. With compute_once=True,
    a native planner may also use certificates valid for its stricter
    compute-once schedule; the original selection and bound do not change.

    >>> from deinsum import analyze_certified, gemm
    >>> seed, = propose_tile_seeds(analyze_certified(gemm(8, 8, 3), 16))
    >>> seed.sides, seed.extent_adjustments
    ((('i', 4), ('j', 4), ('k', 3)), ('k',))
    >>> seed.free_sides, seed.reduction_axes
    ((('i', 4), ('j', 4)), ('k',))
    """
    if type(compute_once) is not bool:
        raise ValueError("compute_once must be Boolean")
    if not isinstance(selection.program, (Program,OrderedProgram)) or selection.capacity < 1 or selection.infeasible is not None:
        return ()
    program = selection.program
    seeds,seen = [],set()
    candidates = (tuple(c for c in selection.candidates if c.scope.covers(frozenset()))
                  if compute_once and isinstance(program,Program) else selection.applicable)
    for candidate in candidates:
        proof = candidate.proof
        if len(candidate.statements)!=1:
            continue
        name, = candidate.statements
        statement = program.statement(name)
        if candidate.count.capacity != selection.capacity:
            raise ValueError("tile source belongs to a different capacity")
        if isinstance(proof,SymbolicReport):
            if proof.program != program:
                raise ValueError("tile source belongs to a different declaration")
            tile = proof.tile
        elif ((isinstance(proof,GroupCertificate) and candidate.method=="group cover")
              or (isinstance(proof,VertexProjectionCertificate) and
                  candidate.witness.kind=="address union")):
            if isinstance(proof,VertexProjectionCertificate) and proof.program!=program:
                raise ValueError("tile source belongs to a different declaration")
            cover = candidate.count.cover
            accesses = proof.roles if isinstance(proof,VertexProjectionCertificate) else statement.accesses
            if (cover is None or statement.bounds or any(a.has_offsets for a in accesses)
                    or len({a.name for a in accesses})!=len(accesses)):
                continue
            factor,_ = continuous_intensity(monomial_cap(cover.weights,"X"))
            tile = _box(cover,accesses,program.axes[name],factor)
        else:
            continue
        if not tile:
            continue
        sides = tuple((a,_clipped_floor(length,selection.capacity,program.extents[a]))
                      for a,length in tile)
        outside = tuple(a for a,length in tile
                        for power,degree in (length.raised({"S":selection.capacity}),)
                        if not 1<=power<=program.extents[a]**degree)
        key = (name,sides,outside)
        if key not in seen:
            seen.add(key)
            seeds.append(TileSeed(candidate,sides,tuple(statement.reduction),outside))
    return tuple(seeds)

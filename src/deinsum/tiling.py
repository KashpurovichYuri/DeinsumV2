"""Derive integer tile hints from certified analysis, without choosing schedules.

A phase equality box concerns an address budget X, not fast residency S.
This layer specializes and clips geometry only. The schedule planner
can stream, cut, reduce or ignore these hints.
"""

from dataclasses import dataclass

from ._phase_algebra import PowerProduct
from .model import Program
from .proofs import ProofCandidate, ProofSelection
from .symbolic import SymbolicReport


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


def propose_tile_seeds(selection: ProofSelection) -> tuple[TileSeed, ...]:
    """Specialize the available applicable equality boxes as geometric hints.

    Inspect all applicable candidates, not merely the selected strongest
    finite count. Skip proof rules without an explicit equality shape.
    This first adapter recognizes single-statement symbolic boxes; empty
    results mean no supported seed, not scheduling infeasibility.

    >>> from deinsum import analyze_certified, gemm
    >>> seed, = propose_tile_seeds(analyze_certified(gemm(8, 8, 3), 16))
    >>> seed.sides, seed.extent_adjustments
    ((('i', 4), ('j', 4), ('k', 3)), ('k',))
    >>> seed.free_sides, seed.reduction_axes
    ((('i', 4), ('j', 4)), ('k',))
    """
    if not isinstance(selection.program, Program) or selection.capacity < 1:
        return ()
    program = selection.program
    seeds = []
    for candidate in selection.applicable:
        proof = candidate.proof
        if not isinstance(proof, SymbolicReport) or not proof.tile:
            continue
        name, = candidate.statements
        if proof.program != program or candidate.count.capacity != selection.capacity:
            raise ValueError("tile source belongs to a different declaration or capacity")
        sides = tuple((a,_clipped_floor(length,selection.capacity,program.extents[a]))
                      for a,length in proof.tile)
        seeds.append(TileSeed(candidate,sides,tuple(program.statement(name).reduction),
                              proof.extent_violations(selection.capacity)))
    return tuple(seeds)

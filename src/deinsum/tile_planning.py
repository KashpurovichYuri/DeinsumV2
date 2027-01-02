"""Plan memory-safe streamed output tiles from phase geometry, without replay.

The current physical policy materializes each fresh rectangular stage and
streams the entire ordered reduction once per output tile. It proves a
sufficient footprint and a traffic upper bound directly from projections.
It does not generate an order, select a fusion or assert optimality.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from math import prod

from .bounds import UnsupportedProof
from .model import Program
from .proofs import ProofSelection
from .tiling import TileSeed, propose_tile_seeds


@dataclass(frozen=True)
class StreamTile:
    """Describe a clipped free-axis tile and certified conservative costs."""

    statement: str
    sides: tuple[tuple[str,int],...]
    footprint: int
    reads_upper: int
    writes: int
    seed: TileSeed | None = None

    @property
    def traffic_upper(self) -> int:
        """Return the sum of the projection read bound and required stores."""
        return self.reads_upper+self.writes


@dataclass(frozen=True)
class StreamPlan:
    """Bind a whole-program compute-once materialized-stage tile policy."""

    selection: ProofSelection
    tiles: tuple[StreamTile,...]

    @property
    def capacity(self) -> int:
        """Return the fast-memory capacity used for every tile."""
        return self.selection.capacity

    @property
    def peak_upper(self) -> int:
        """Bound every stage's simultaneous resident words."""
        return max((t.footprint for t in self.tiles),default=0)

    @property
    def traffic_upper(self) -> int:
        """Bound the traffic of this concrete policy, not its lower bound."""
        return sum(t.traffic_upper for t in self.tiles)


def _roles(program, name):
    """Check the scope of materialized output-stationary streaming."""
    s = program.statement(name)
    if (s.bounds or program.updates_in_place(name) or program.same_statement_reads(name)
            or any(a.has_offsets or len(set(a.axes))!=len(a.axes) for a in s.accesses)
            or any(a.name==s.output.name and a!=s.output for a in s.operands)):
        raise UnsupportedProof(f"{name}: streamed tiles require fresh rectangular coordinate storage")
    return tuple(a for a in s.operands if a!=s.output)


def certify_stream_tile(program: Program, name: str, sides: Mapping[str,int], *,
                        seed: TileSeed | None = None) -> StreamTile:
    """Derive the footprint and transfer bound for an integer output tile.

    Hold the output tile across the reduction. Each step loads the union
    of its operand words; summing the individual rectangular projections
    upper-bounds that union even for aliased operands. Reloading at every
    reduction step is intentional. Stores visit all output addresses once.

    >>> from deinsum import gemm
    >>> tile = certify_stream_tile(gemm(8, 8, 8), "C", {"i": 3, "j": 3})
    >>> tile.footprint, tile.reads_upper, tile.writes
    (15, 384, 64)
    """
    if not isinstance(program,Program):
        raise TypeError("expected a native Program")
    factors = _roles(program,name)
    free = program.free_axes(name)
    if (set(sides)!=set(free) or any(type(n) is not int or not 1<=n<=program.extents[a]
                                     for a,n in sides.items())):
        raise ValueError("require one in-extent positive integer side per free axis")
    if seed is not None and seed.statement!=name:
        raise ValueError("tile seed belongs to a different statement")
    depth = prod(program.extents[a] for a in program.statement(name).reduction)
    footprint = prod(sides.values())+sum(prod(sides[a] for a in free if a in f.axes) for f in factors)
    reads = depth*sum(prod(program.extents[a] if a in f.axes else
                           (program.extents[a]+sides[a]-1)//sides[a]
                           for a in free) for f in factors)
    writes = prod(program.extents[a] for a in free)
    return StreamTile(name,tuple((a,sides[a]) for a in free),footprint,reads,writes,seed)


def _largest(upper, fits):
    """Find the largest integer in a monotone feasible interval starting at one."""
    if not fits(1):
        raise UnsupportedProof("unit tile has no certified streamed footprint at this capacity")
    low,high=1,upper
    while low<high:
        middle=(low+high+1)//2
        if fits(middle):
            low=middle
        else:
            high=middle-1
    return low


def _plan_stage(program,name,capacity,seeds):
    """Try seed-scaled, axis-balanced and incidence-bundle-balanced tiles.

    The shape search is a bounded family of monotone integer bisections
    and coordinate refinements, not a nonlinear optimizer. Choose the
    smallest analytic traffic bound of the proposed shapes.
    """
    roles=_roles(program,name)
    free=tuple(program.free_axes(name))
    ext=program.extents
    unit=dict.fromkeys(free,1)
    def certify(sides,seed=None):
        return certify_stream_tile(program,name,sides,seed=seed)
    def fits(sides):
        return certify(sides).footprint<=capacity
    if not fits(unit):
        raise UnsupportedProof(f"{name}: no certified unit streamed footprint (this is not an infeasibility proof)")

    candidates=[]
    def add(shape,upper,seed=None):
        scale=_largest(max(1,upper),lambda t:fits(shape(t)))
        sides=shape(scale)
        candidates.append(certify(sides,seed))
        # Grow in both axis orders to absorb clipping slack; traffic
        # is nonincreasing in every side at fixed other sides.
        for order in (free,tuple(reversed(free))):
            grown=dict(sides)
            for a in order:
                grown[a]=_largest(ext[a],lambda n:fits({**grown,a:n}))
            candidates.append(certify(grown,seed))

    add(lambda t:{a:min(ext[a],t) for a in free},max((ext[a] for a in free),default=1))
    groups={}
    for a in free:
        groups.setdefault(tuple(i for i,f in enumerate(roles) if a in f.axes),[]).append(a)

    def bundle_shape(t,reverse=False,batch_one=False):
        sides={}
        for members,axes in groups.items():
            left=1 if batch_one and len(members)==len(roles) else t
            for a in reversed(axes) if reverse else axes:
                sides[a]=min(ext[a],max(1,left))
                left//=sides[a]
        return sides

    max_bundle=max((prod(ext[a] for a in axes) for axes in groups.values()),default=1)
    for reverse in (False,True):
        for batch_one in (False,True):
            add(lambda t:bundle_shape(t,reverse,batch_one),max_bundle)
    for seed in seeds:
        proposed=dict(seed.free_sides)
        maximum=max(proposed.values(),default=1)
        add(lambda t:{a:max(1,proposed[a]*t//maximum) for a in free},maximum,seed)
    # Prefer the lower communication upper bound; break ties by larger
    # output tiles and then the earlier proposal, with no optimum claim.
    return min(candidates,key=lambda c:(c.traffic_upper,-prod(n for _,n in c.sides),c.seed is None))


def plan_streamed_tiles(selection: ProofSelection) -> StreamPlan:
    """Plan all stages of a native rectangular program without point enumeration.

    Accept the stricter compute-once schedule under every native
    recomputation permission. Geometry from a strict certificate may
    guide that schedule without changing the requested lower bound.
    Refuse unsupported schedules instead of labeling them infeasible.

    >>> from deinsum import analyze_certified, gemm
    >>> plan = plan_streamed_tiles(analyze_certified(gemm(8,8,8),16))
    >>> plan.peak_upper <= 16, plan.traffic_upper >= plan.selection.lower_bound
    (True, True)
    """
    if not isinstance(selection.program,Program):
        raise UnsupportedProof("streamed output tiles currently require a native Program")
    if selection.infeasible is not None or selection.capacity<1:
        raise UnsupportedProof("analysis supplied no feasible mandatory update capacity")
    seeds=propose_tile_seeds(selection,compute_once=True)
    tiles=tuple(_plan_stage(selection.program,name,selection.capacity,
                            tuple(s for s in seeds if s.statement==name))
                for name in selection.program.statements)
    return StreamPlan(selection,tiles)

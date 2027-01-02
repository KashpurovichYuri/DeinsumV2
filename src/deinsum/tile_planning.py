"""Plan memory-safe streamed output tiles from phase geometry, without replay.

The current physical policy materializes each fresh rectangular stage and
streams contiguous blocks of the ordered reduction per output tile. It proves a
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
class TensorBlock:
    """Record a role's full storage shape and maximal resident projection.

    Multiple aliased roles may report the same physical storage. Their
    block sizes are summed conservatively, not counted as separate tensors
    in the original declaration.
    """
    array: str
    axes: str
    full_shape: tuple[int,...]
    tile_shape: tuple[int,...]

    @property
    def full_words(self) -> int:
        """Count the full logical storage allocation."""
        return prod(self.full_shape)

    @property
    def resident_words(self) -> int:
        """Count the maximum full projected block."""
        return prod(self.tile_shape)


@dataclass(frozen=True)
class StreamTile:
    """Describe a clipped free-axis tile and certified conservative costs."""

    statement: str
    sides: tuple[tuple[str,int],...]
    footprint: int
    reads_upper: int
    writes: int
    seed: TileSeed | None = None
    reduction_sides: tuple[tuple[str,int],...] = ()
    blocks: tuple[TensorBlock,...] = ()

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
    def intermediate_blocks(self) -> tuple[TensorBlock,...]:
        """Describe the full and resident materialized intermediate outputs."""
        return tuple(t.blocks[-1] for t in self.tiles
                     if t.statement in self.selection.program.intermediates)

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


def _reduction_order(program,name):
    """Return the actual per-address chain order, not attribute spelling."""
    s=program.statement(name)
    return tuple(a for a in program.loop_order(name) if a in s.reduction)


def certify_stream_tile(program: Program, name: str, sides: Mapping[str,int], *,
                        reduction_sides: Mapping[str,int] | None = None,
                        seed: TileSeed | None = None) -> StreamTile:
    """Derive integer output and contiguous reduction-block memory and traffic.

    Hold the output across its complete ordered chain. Each reduction block
    loads the union of factor projections once, before executing that
    block in order. A rectangular block of the chain is contiguous if
    all outer reduction axes have side one, followed by a blocked axis
    and the full inner suffix. Reject any noncontiguous shape.

    Every factor contributes its exact clipped projection counts before
    alias deduplication. Store each output address once, including the
    materialized intermediate outputs of preceding stages.

    >>> from deinsum import gemm
    >>> tile = certify_stream_tile(gemm(8, 8, 8), "C", {"i": 3, "j": 3})
    >>> tile.footprint, tile.reads_upper, tile.writes
    (15, 384, 64)
    >>> block = certify_stream_tile(gemm(8,8,8), "C", {"i":2,"j":2}, reduction_sides={"k":3})
    >>> block.blocks[0].tile_shape, block.footprint
    ((2, 3), 16)
    """
    if not isinstance(program,Program):
        raise TypeError("expected a native Program")
    factors = _roles(program,name)
    free = program.free_axes(name)
    reduction = _reduction_order(program,name)
    ext=program.extents
    red=dict.fromkeys(reduction,1) if reduction_sides is None else dict(reduction_sides)
    if (set(sides)!=set(free) or set(red)!=set(reduction) or
            any(type(n) is not int or not 1<=n<=ext[a] for a,n in (*sides.items(),*red.items()))):
        raise ValueError("require one in-extent positive integer side per free and reduction axis")
    for pos,a in enumerate(reduction):
        if red[a]>1 and any(red[b]!=ext[b] for b in reduction[pos+1:]):
            raise ValueError("reduction block is not contiguous in the declared chain order")
    if seed is not None and seed.statement!=name:
        raise ValueError("tile seed belongs to a different statement")
    shape={**sides,**red}
    axes=(*free,*reduction)
    def project(access):
        """Describe the maximal in-tile projection of one role."""
        return TensorBlock(access.name,access.axes,tuple(ext[a] for a in access.axes),
                           tuple(shape[a] for a in access.axes))
    blocks=tuple(project(a) for a in (*factors,program.statement(name).output))
    footprint=sum(b.resident_words for b in blocks)
    reads=sum(prod(ext[a] if a in f.axes else (ext[a]+shape[a]-1)//shape[a] for a in axes)
              for f in factors)
    writes=blocks[-1].full_words
    return StreamTile(name,tuple((a,sides[a]) for a in free),footprint,reads,writes,seed,
                      tuple((a,red[a]) for a in reduction),blocks)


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
    """Try seed-scaled and balanced contiguous-block shapes.

    Retain every single-step candidate. Where a factor misses a reduction
    coordinate, consider each legal full-suffix block family as well.
    Bisections and coordinate growth propose candidates, not a global
    optimum. All intermediate sizes and projection counts are analytic.
    """
    roles=_roles(program,name)
    free=tuple(program.free_axes(name))
    reduction=_reduction_order(program,name)
    ext=program.extents
    unit=dict.fromkeys((*free,*reduction),1)
    def certify(shape,seed=None):
        return certify_stream_tile(program,name,{a:shape[a] for a in free},
                                   reduction_sides={a:shape[a] for a in reduction},seed=seed)
    def fits(shape):
        return certify(shape).footprint<=capacity
    if not fits(unit):
        raise UnsupportedProof(f"{name}: no certified unit streamed footprint (this is not an infeasibility proof)")
    candidates=[]
    def add(shape,upper,variable,seed=None):
        if not fits(shape(1)):
            return
        scale=_largest(max(1,upper),lambda t:fits(shape(t)))
        sides=shape(scale)
        candidates.append(certify(sides,seed))
        # Grow in both axis orders to absorb clipping slack; traffic
        # is nonincreasing in every side at fixed other sides.
        for order in (variable,tuple(reversed(variable))):
            grown=dict(sides)
            for a in order:
                grown[a]=_largest(ext[a],lambda n:fits({**grown,a:n}))
            candidates.append(certify(grown,seed))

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

    # The old unit-reduction policy is always considered.
    families=[(None,dict.fromkeys(reduction,1))]
    # If all factors depend on every reduction coordinate, increasing
    # reduction sides only increases footprint at fixed free sides.
    if any(a not in f.axes for f in roles for a in reduction):
        for pos,a in enumerate(reduction):
            if ext[a]>1:
                fixed={b:(ext[b] if i>pos else 1) for i,b in enumerate(reduction)}
                families.append((a,fixed))

    max_free=max((ext[a] for a in free),default=1)
    max_bundle=max((prod(ext[a] for a in axes) for axes in groups.values()),default=1)
    for pivot,fixed in families:
        variable=free+((pivot,) if pivot is not None else ())
        max_red=ext[pivot] if pivot is not None else 1
        def shape_for(t,free_shape,pivot_side=None):
            shape={**fixed,**free_shape(t)}
            if pivot is not None:
                shape[pivot]=min(ext[pivot],t if pivot_side is None else pivot_side(t))
            return shape
        add(lambda t:shape_for(t,lambda x:{a:min(ext[a],x) for a in free}),
            max(max_free,max_red),variable)
        if pivot is not None:
            # Favor free geometry first, then absorb slack by growing
            # the chosen reduction side (and vice versa in refinement).
            add(lambda t:shape_for(t,lambda x:{a:min(ext[a],x) for a in free},lambda x:1),
                max_free,variable)
        for reverse in (False,True):
            for batch_one in (False,True):
                add(lambda t:shape_for(t,lambda x:bundle_shape(x,reverse,batch_one)),
                    max(max_bundle,max_red),variable)
        for seed in seeds:
            proposed=dict(seed.sides)
            maximum=max((proposed[a] for a in variable),default=1)
            add(lambda t:shape_for(t,lambda x:{a:max(1,proposed[a]*x//maximum) for a in free},
                                  lambda x:max(1,proposed[pivot]*x//maximum)),
                maximum,variable,seed)
    # Prefer the lower traffic, then larger output tiles. Preserve seed
    # provenance on ties; the selected shape need not be an equality box.
    return min(candidates,key=lambda c:(c.traffic_upper,-prod(n for _,n in c.sides),c.seed is None,
                                       c.footprint))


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

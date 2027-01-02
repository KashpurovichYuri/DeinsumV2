"""Lower streamed tile policies into traces and verify them independently."""

from itertools import product
from math import prod

from .model import Move, Word
from .replay import replay
from .tile_planning import StreamPlan, certify_stream_tile


def trace_streamed_tiles(plan: StreamPlan):
    """Execute each clipped output tile in declared reduction order.

    Keep its accumulator words resident, load factor unions for one
    reduction step and explicitly release them before the next. Store
    every completed stage output before advancing to the next stage.
    Recheck integer policies rather than trusting recorded footprints.
    """
    p=plan.selection.program
    if tuple(t.statement for t in plan.tiles)!=tuple(p.statements):
        raise ValueError("tile policy must contain the entire declaration in order")
    for tile in plan.tiles:
        name=tile.statement
        s=p.statement(name)
        sides=dict(tile.sides)
        if tile!=certify_stream_tile(p,name,sides,seed=tile.seed) or tile.footprint>plan.capacity:
            raise ValueError("tile policy has an invalid footprint or count")
        free=p.free_axes(name)
        depth=prod(p.extents[a] for a in s.reduction)
        for starts in product(*(range(0,p.extents[a],sides[a]) for a in free)):
            ranges=(range(start,min(start+sides[a],p.extents[a])) for a,start in zip(free,starts))
            outputs=tuple(Word(name,s.output.coordinates(coords,free)) for coords in product(*ranges))
            for step in range(depth):
                points=tuple(p.producer(word,step) for word in outputs)
                operands=tuple(dict.fromkeys(w for point in points for w in p.words(point)[:-1]
                                              if w.array!=name))
                for w in operands:
                    yield Move("load",w)
                yield from points
                for w in operands:
                    yield Move("drop",w)
            for w in outputs:
                yield Move("store",w)
                yield Move("drop",w)


def replay_streamed_tiles(plan: StreamPlan, inputs=None):
    """Replay a physical policy and check its predicted upper and lower bounds.

    >>> from deinsum import analyze_certified, gemm, plan_streamed_tiles
    >>> plan = plan_streamed_tiles(analyze_certified(gemm(4,4,4),8))
    >>> run = replay_streamed_tiles(plan)
    >>> run.peak <= plan.capacity, plan.selection.lower_bound <= run.traffic <= plan.traffic_upper
    (True, True)
    """
    result=replay(plan.selection.program,inputs,plan.capacity,trace_streamed_tiles(plan),recomputation=False)
    if (result.peak>plan.peak_upper or result.traffic>plan.traffic_upper
            or result.traffic<plan.selection.lower_bound or result.updates!=plan.selection.program.work):
        raise ValueError("streamed trace disagrees with certified counts")
    return result

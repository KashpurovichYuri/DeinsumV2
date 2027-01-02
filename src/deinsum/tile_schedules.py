"""Lower streamed tile policies into traces and verify them independently."""

from itertools import product
from math import prod

from .model import Move, Word
from .replay import replay
from .tile_planning import StreamPlan, certify_stream_tile


def trace_streamed_tiles(plan: StreamPlan):
    """Execute each clipped output tile in declared reduction order.

    Keep accumulator words resident, load factor unions for one
    contiguous reduction block and explicitly release them before the next. Store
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
        red=dict(tile.reduction_sides)
        if tile!=certify_stream_tile(p,name,sides,reduction_sides=red,seed=tile.seed) or tile.footprint>plan.capacity:
            raise ValueError("tile policy has an invalid footprint or count")
        free=p.free_axes(name)
        reduction=tuple(red)
        for starts in product(*(range(0,p.extents[a],sides[a]) for a in free)):
            ranges=(range(start,min(start+sides[a],p.extents[a])) for a,start in zip(free,starts))
            outputs=tuple(Word(name,s.output.coordinates(coords,free)) for coords in product(*ranges))
            for rstarts in product(*(range(0,p.extents[a],red[a]) for a in reduction)):
                start=0
                for a,index in zip(reduction,rstarts):
                    start=start*p.extents[a]+index
                length=prod(min(red[a],p.extents[a]-index) for a,index in zip(reduction,rstarts))
                # Generate the projected read union from the exact points.
                # The second pass emits them in the same contiguous order
                # without keeping an entire block of point objects resident.
                steps=range(start,start+length)
                operands=tuple(dict.fromkeys(w for step in steps for word in outputs
                                              for w in p.words(p.producer(word,step))[:-1]
                                              if w.array!=name))
                for w in operands:
                    yield Move("load",w)
                for step in steps:
                    for word in outputs:
                        yield p.producer(word,step)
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

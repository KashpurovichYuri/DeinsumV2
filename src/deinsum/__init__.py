"""Declare ordered dense programs and measure sequential I/O in scalar words.

>>> p = gemm(1, 1, 2)
>>> run = replay(p, {"A": [[2, -3]], "B": [[4], [5]]}, 3, schedule_in_statement_order(p))
>>> run.outputs, run.reads, run.writes, run.peak
({'C': [[-7]]}, 4, 1, 3)
"""

from .bounds import PhaseBound, phase_bound, phase_bounds, phase_local_holds, three_projection_bound
from .covers import WorkCap, uncovered_axes
from .exact import Threshold, legal_orders, live_counts, min_capacity_at_compulsory_traffic, peak_histogram
from .graphs import DagExcerpt, Dependency, dependency_excerpt, each_intermediate_feeds_one_consumer
from .kernels.fusion import consume_each_h, fusion, recompute_h_after_split, recompute_h_in_place
from .kernels.gemm import gemm, tile_gemm_output
from .kernels.mttkrp import (
    candidate_schedules, mttkrp, one_extra_read_witness, recompute_x_in_box, reuse_each_x_across_rows,
    store_x_then_tile_u,
)
from .model import Access, Move, Point, Program, Statement, Word
from .replay import Replay, replay
from .schedules import (
    best_feasible_candidate_by_replay, box_updates, emit_moves_for_grouped_updates, replay_candidates,
    schedule_in_statement_order,
)

__all__ = [
    "Access", "DagExcerpt", "Dependency", "Move", "Point", "Program", "Replay", "Statement", "Threshold", "Word",
    "best_feasible_candidate_by_replay", "box_updates", "candidate_schedules", "consume_each_h", "dependency_excerpt",
    "emit_moves_for_grouped_updates", "fusion", "gemm", "legal_orders", "live_counts",
    "min_capacity_at_compulsory_traffic", "mttkrp", "one_extra_read_witness", "peak_histogram", "phase_bound",
    "phase_bounds", "phase_local_holds", "recompute_h_after_split", "recompute_h_in_place", "recompute_x_in_box",
    "replay", "replay_candidates", "reuse_each_x_across_rows", "schedule_in_statement_order",
    "store_x_then_tile_u", "three_projection_bound", "tile_gemm_output", "uncovered_axes", "WorkCap",
    "each_intermediate_feeds_one_consumer",
]

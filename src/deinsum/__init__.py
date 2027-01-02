"""Declare ordered dense programs and measure sequential I/O in scalar words.

>>> p = gemm(1, 1, 2)
>>> run = replay(p, {"A": [[2, -3]], "B": [[4], [5]]}, 3, trace_in_statement_order(p))
>>> run.outputs, run.reads, run.writes, run.peak
({'C': [[-7]]}, 4, 1, 3)
"""

from ._symbolic_domain import Polynomial
from .analyze import (
    Candidate, Certificate, Group, GroupCertificate, Infeasible, Miss, NoFit, Report, SoapReference, Strategy, analyze_io,
)
from .bounds import EVERY_TRACE, ChargedClass, PhaseBound, PhaseLocal, Scope, Stop, UnsupportedProof, cover_counts, group_counts, phase_bound, phase_bounds, phase_local_holds, three_projection_bound
from .covers import Cover, WorkCap, cover_family, optimal_cover, rational_power, tile_constants, tensor_weights, uncovered_axes
from .extents import ExtentBound, ExtentCap, ExtentEnvelope, Inequality, analyze_extents
from .exact import Threshold, legal_orders, live_counts, min_capacity_at_compulsory_traffic, peak_histogram
from .graphs import (
    AccessEdge, DagExcerpt, Dependency, StatementGroup, SymbolicGraph, candidate_groups, dependency_excerpt, each_intermediate_feeds_one_consumer,
    statement_group, symbolic_graph,
)
from .joint_products import JointProductCertificate, JointSupplyCertificate, LocalAvailability, RecursiveSupplyCertificate, RecursiveSupplyClass, SupplyCap, analyze_joint_products, analyze_joint_supply, analyze_recursive_supply
from .kernels.controls import (
    cholesky, deinsum_chain, example_one, fixed_tap_filter, lu, polybench_three_mm, ri_tk, right_looking_cholesky, short_inner, st1, symmetrized_product, symm,
    syrk, three_mm, three_tap_filter, triangular_syrk, triangular_sum, trmm, two_mm, uneven_split,
)
from .kernels.fusion import consume_each_h, fusion, recompute_h_after_split, recompute_h_in_place
from .kernels.ordered import scaled_gemm, scaled_syrk, ordered_lu, ordered_cholesky
from .kernels.gemm import gemm, tile_gemm_output
from .kernels.mttkrp import (
    candidate_schedules, mttkrp, one_extra_read_witness, recompute_x_in_box, reuse_each_x_across_rows,
    store_x_then_tile_u,
)
from .model import Access, ImageSize, Move, Point, Program, Statement, Word
from .ordered import OrderedProgram, Version, VersionGroup, VersionLedger, VersionUpdate, compile_versions
from .ordered_projections import OrderedProjectionCertificate, analyze_ordered_projections
from .vertex_projections import (VertexProjectionCertificate, VertexTerminalCertificate,
                                 analyze_vertex_projections, analyze_vertex_terminal_roles)
from .vertex_replay import Occurrence, VertexMove, VertexReplay, lift_physical_trace, replay_vertices
from .ordered_replay import replay_ordered, trace_ordered
from .replay import Replay, replay
from .projections import AffinePairProjection, Translation1D, translated_inputs
from .sweeps import RepeatedAssignments, SweepPoint, jacobi1d
from .sweep_memory import SweepMemory, sweep_memory
from .sweep_replay import replay_sweeps, trace_sweeps
from .space_time import SpaceTimeBound, SpaceTimeCertificate, analyze_space_time, incoming_versions
from .schedules import (
    BOX_SIDE, STRATEGIES, BoxOrder, BoxSequence, Order, StatementOrder, best_feasible_candidate_by_replay, box_sides, box_spans, box_supplies,
    box_updates, candidate_orders, emit_moves_for_grouped_updates, least_cost, makes_once, replay_candidates,
    schedule_in_statement_order, trace_in_statement_order,
)
from ._phase_algebra import PowerProduct, SymbolicTerm
from .symbolic import StatementVolume, SymbolicReport, analyze_symbolic
from .version_projections import ProjectionCandidate, ProjectionReport, analyze_projections
from .proofs import CapacityWitness, ProofCandidate, ProofRefusal, ProofSelection, analyze_certified
from .einsum import EinsumDeclaration, declare_einsum
from .tiling import TileSeed, propose_tile_seeds
from .tile_planning import TensorBlock, StreamTile, StreamPlan, certify_stream_tile, plan_streamed_tiles
from .tile_schedules import trace_streamed_tiles, replay_streamed_tiles
from .solvers import PROPOSERS, CoverProposer, HighsProposer, VertexProposer, cover_proposer

__all__ = [
    "EinsumDeclaration", "declare_einsum",
    "TensorBlock", "StreamTile", "StreamPlan", "certify_stream_tile", "plan_streamed_tiles", "trace_streamed_tiles", "replay_streamed_tiles",
    "OrderedProgram", "Version", "VersionGroup", "VersionLedger", "VersionUpdate", "compile_versions", "replay_ordered", "trace_ordered",
    "VertexProjectionCertificate", "analyze_vertex_projections",
    "VertexTerminalCertificate", "analyze_vertex_terminal_roles",
    "Occurrence", "VertexMove", "VertexReplay", "lift_physical_trace", "replay_vertices",
    "scaled_gemm", "scaled_syrk", "ordered_lu", "ordered_cholesky", "OrderedProjectionCertificate", "analyze_ordered_projections",
    "BOX_SIDE", "Access", "AccessEdge", "BoxOrder", "BoxSequence", "Candidate", "Certificate", "ChargedClass", "Cover", "CoverProposer", "DagExcerpt",
    "Dependency", "Group", "HighsProposer", "ImageSize", "Infeasible", "Miss", "Move", "NoFit", "Order", "Point", "Program", "PROPOSERS", "Replay",
    "EVERY_TRACE", "GroupCertificate", "PhaseLocal", "Report", "Scope", "SoapReference", "Statement", "StatementOrder",
    "STRATEGIES", "Stop", "Strategy", "StatementGroup", "SymbolicGraph", "Threshold", "VertexProposer", "Word", "analyze_io", "analyze_certified", "CapacityWitness", "ProofCandidate", "ProofRefusal", "ProofSelection", "TileSeed", "propose_tile_seeds", "UnsupportedProof",
    "best_feasible_candidate_by_replay", "box_sides", "box_spans", "box_supplies", "box_updates", "candidate_groups", "candidate_orders", "candidate_schedules",
    "cholesky", "consume_each_h",
    "cover_counts", "cover_family", "cover_proposer", "deinsum_chain",
    "dependency_excerpt",
    "emit_moves_for_grouped_updates", "example_one", "fixed_tap_filter", "fusion", "gemm", "group_counts", "least_cost", "legal_orders", "live_counts", "lu",
    "makes_once",
    "min_capacity_at_compulsory_traffic", "mttkrp", "one_extra_read_witness", "optimal_cover", "peak_histogram",
    "phase_bound", "phase_bounds", "polybench_three_mm", "phase_local_holds", "rational_power", "recompute_h_after_split",
    "recompute_h_in_place", "recompute_x_in_box", "replay", "replay_candidates", "reuse_each_x_across_rows", "ri_tk", "right_looking_cholesky",
    "schedule_in_statement_order", "short_inner", "st1", "store_x_then_tile_u", "symmetrized_product", "symm", "syrk", "statement_group", "symbolic_graph",
    "tensor_weights", "three_mm", "three_projection_bound", "three_tap_filter", "triangular_syrk",
    "tile_constants", "tile_gemm_output", "trace_in_statement_order", "triangular_sum", "trmm", "two_mm", "uneven_split", "uncovered_axes",
    "WorkCap", "Polynomial", "PowerProduct", "StatementVolume", "SymbolicReport", "SymbolicTerm", "analyze_symbolic",
    "each_intermediate_feeds_one_consumer", "ProjectionCandidate", "ProjectionReport", "analyze_projections", "JointProductCertificate", "analyze_joint_products", "JointSupplyCertificate", "SupplyCap", "analyze_joint_supply", "LocalAvailability", "RecursiveSupplyCertificate", "RecursiveSupplyClass", "analyze_recursive_supply", "Translation1D", "translated_inputs", "AffinePairProjection", "RepeatedAssignments", "SweepPoint", "jacobi1d", "SweepMemory", "sweep_memory", "SpaceTimeBound", "SpaceTimeCertificate", "analyze_space_time", "incoming_versions", "replay_sweeps", "trace_sweeps", "ExtentBound", "ExtentCap", "ExtentEnvelope", "Inequality", "analyze_extents",
]

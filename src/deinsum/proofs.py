"""Select native finite I/O proofs without constructing or replaying schedules.

Each proof rule derives and rechecks its own structural certificate.
The selector only compares applicable finite counts at one capacity,
never adds overlapping bounds or interprets an asymptote as a count.
"""

from dataclasses import dataclass
from typing import Literal

from ._phase_algebra import SymbolicTerm
from ._symbolic_domain import dimension_map
from ._group_proofs import GroupCertificate, certify_group
from .bounds import PhaseBound, Scope, UnsupportedProof
from .extents import ExtentBound, ExtentEnvelope, analyze_extents
from .graphs import candidate_groups
from .joint_products import (
    JointProductCertificate, RecursiveSupplyCertificate, analyze_joint_products, analyze_recursive_supply,
)
from .model import Point, Program, Word
from .ordered import OrderedProgram, Version, compile_versions
from .ordered_projections import OrderedProjectionCertificate, analyze_ordered_projections
from .vertex_projections import (VertexProjectionCertificate, VertexTerminalCertificate,
                                 analyze_vertex_projections, analyze_vertex_terminal_roles)
from .replay import Rule, resolve_rule
from .space_time import SpaceTimeBound, SpaceTimeCertificate, analyze_space_time
from .sweep_memory import sweep_memory
from .sweeps import RepeatedAssignments, SweepPoint
from .symbolic import SymbolicReport, analyze_symbolic
from .version_projections import ProjectionCandidate, ProjectionReport, analyze_projections


Proof = (GroupCertificate | SymbolicReport | ExtentEnvelope | ProjectionReport |
         JointProductCertificate | RecursiveSupplyCertificate | SpaceTimeCertificate |
         OrderedProjectionCertificate | VertexProjectionCertificate | VertexTerminalCertificate)


@dataclass(frozen=True)
class ProofCandidate:
    """Record a finite count and the original witness, not an attaining schedule."""
    method: str
    statements: tuple[str, ...]
    work: int
    count: PhaseBound
    proof: Proof
    continuous: SymbolicTerm | None = None
    regime: str | None = None
    witness: ExtentBound | ProjectionCandidate | SpaceTimeBound | None = None

    @property
    def scope(self) -> Scope:
        """Return the finite count's scope; do not maintain a second copy."""
        return self.count.scope


@dataclass(frozen=True)
class ProofRefusal:
    """Identify a rule outside its certified structural scope."""
    method: str
    statements: tuple[str, ...]
    reason: str


@dataclass(frozen=True)
class CapacityWitness:
    """Identify a mandatory update whose simultaneous words cannot fit."""
    point: Point | SweepPoint
    words: tuple[Word, ...]
    versions: tuple[Version,...] = ()


@dataclass(frozen=True)
class ProofSelection:
    """Bind all checked alternatives and refusals to one declaration and contract.

    The strict native sweep contract has no intermediate-repeat permissions.
    A missing sweep memory ledger yields only a zero floor, explicitly
    named in refusals. A witnessed impossible update is different from
    missing a proof rule. No candidate schedule is constructed here.
    """
    program: Program | RepeatedAssignments | OrderedProgram
    capacity: int
    contract: Literal["ordered native", "ordered physical sweeps",
                      "strict physical ordered versions", "fixed CDAG vertices"]
    permitted: frozenset[str]
    compulsory: int
    candidates: tuple[ProofCandidate, ...]
    refusals: tuple[ProofRefusal, ...]
    infeasible: CapacityWitness | None = None
    exact_compulsory: bool = True

    @property
    def applicable(self) -> tuple[ProofCandidate, ...]:
        """Return exactly the counts whose scope covers the requested contract."""
        if self.infeasible is not None:
            return ()
        return tuple(c for c in self.candidates if c.scope.covers(self.permitted))

    @property
    def selected(self) -> ProofCandidate | None:
        """Return the strongest tested count strictly improving the floor."""
        return max((c for c in self.applicable if c.count.term > self.compulsory),
                   key=lambda c: c.count.term, default=None)

    @property
    def lower_bound(self) -> int:
        """Return the finite lower bound, or the floor if no count improves it."""
        candidate = self.selected
        return self.compulsory if candidate is None else candidate.count.value


def _capacity_witness(program, capacity):
    """Find a mandatory update exceeding fast capacity, without schedule search."""
    periods = program.period if isinstance(program, RepeatedAssignments) else (program,)
    for step, p in enumerate(periods):
        for name in p.statements:
            point, words = p.update_with_most_words(name)
            if len(words) > capacity:
                return CapacityWitness(SweepPoint(step,point) if isinstance(program, RepeatedAssignments) else point, words)
    return None


def analyze_certified(program: Program | RepeatedAssignments | OrderedProgram, capacity: int, *,
                      recomputation: Rule | None = None, dimensions=None,
                      solver=None, all_groups: bool = False, contract: str | None = None,
                      exact_compulsory: bool = False) -> ProofSelection:
    """Select verified native lower bounds without constructing schedules.

    Try dedicated declaration-wide rules and the old per-statement
    group covers (including mixed and conditional supply). With
    all_groups=True also enumerate the connected SDG groups, which
    can be combinatorial, and try the forest rules for each proper
    group. The whole declaration is tried without this enumeration. The existing
    analyze_io report and its schedule families remain unchanged.

    OrderedProgram defaults to strict physical versions; contract="vertex"
    requests arbitrary vertex repeats (also adapts a Program). Its conservative
    compulsory floor and per-statement proofs are symbolic by default;
    exact_compulsory=True builds the finite graph and checks mandatory slot
    counts as well. No small-size cutoff is hidden in that opt-in.

    For Program, None defaults to the native rule allowing intermediate
    recomputation. RepeatedAssignments uses the separate strict physical
    sweep replay contract; pass False or None, not a vertex-repeat rule.

    >>> from deinsum import three_mm
    >>> p = three_mm(8, 8, 8, 8, 8)
    >>> report = analyze_certified(p, 8)
    >>> report.lower_bound, report.selected.method
    (722, 'recursive supply')
    >>> strict = analyze_certified(p, 8, recomputation=False)
    >>> strict.lower_bound, strict.selected.method
    (994, 'joint compute-once')
    """
    if type(capacity) is not int or capacity < 0 or type(all_groups) is not bool:
        raise ValueError("capacity must be nonnegative integral and all_groups boolean")
    if contract not in (None,"physical","vertex") or type(exact_compulsory) is not bool:
        raise ValueError("contract must be None, physical or vertex and exact_compulsory Boolean")
    if contract in ("physical","vertex") and isinstance(program,Program):
        program = OrderedProgram.from_program(program)
    if isinstance(program,OrderedProgram):
        if (recomputation is not None and recomputation is not
                (contract=="vertex")):
            raise ValueError("ordered analysis uses the selected physical or vertex contract, not partial permissions")
        return _ordered_proofs(program,capacity,vertex=contract=="vertex",dimensions=dimensions,
                               solver=solver,all_groups=all_groups,exact_compulsory=exact_compulsory)
    if contract is not None or exact_compulsory:
        raise ValueError("explicit physical/vertex contracts and exact floor option require ordered declarations")
    if isinstance(program, RepeatedAssignments):
        if recomputation is not None and recomputation is not False:
            raise ValueError("physical sweep replay has no recomputation permission rule")
        if dimensions is not None:
            raise ValueError("declare spatial dimensions on each sweep")
        return _sweep_proofs(program, capacity)
    if not isinstance(program, Program):
        raise TypeError("expected Program, OrderedProgram or RepeatedAssignments")
    # Validate user parameters before any proof-rule refusal can be caught.
    mapping = dict(dimension_map(program, dimensions))
    permitted = resolve_rule(program, True if recomputation is None else recomputation)
    compulsory = program.compulsory
    infeasible = _capacity_witness(program, capacity)
    candidates, refusals = [], []
    names = tuple(program.statements)

    def offer(method, work, count, proof, continuous=None, regime=None, witness=None, statements=names):
        """Attach a verified result to this declaration and capacity."""
        if count.capacity != capacity or count.compulsory != compulsory:
            raise ValueError("proof count disagrees with the requested capacity or compulsory floor")
        candidates.append(ProofCandidate(method, statements, work, count, proof, continuous, regime, witness))

    def derive(method, analyzer, *, selected=names, **parameters):
        """Catch only unsupported structure, not mathematical or solver failures."""
        try:
            return analyzer(program, dimensions=mapping, **parameters)
        except UnsupportedProof as exc:
            refusals.append(ProofRefusal(method, selected, str(exc)))
            return None

    def offer_forest(members):
        joint = derive("joint compute-once", analyze_joint_products,
                       selected=members, statements=members)
        if joint is None:
            refusals.append(ProofRefusal("recursive supply", members, "requires a certified product incidence forest"))
            return
        work = joint.group.work
        offer("joint compute-once", work, joint.finite_bound(capacity), joint,
              joint.term, "unsaturated shared cap before creation and phase corrections", statements=members)
        boundary_modes = [("recursive supply", True)]
        if set(joint.group.imports) & set(joint.group.intermediates):
            boundary_modes.append(("recursive supply (protected imports)", False))
        for method, expand in boundary_modes:
            recursive = derive(method, analyze_recursive_supply, selected=members,
                               statements=members, expand_imports=expand)
            if recursive is not None:
                offer(method, work, recursive.finite_bound(capacity), recursive,
                      recursive.bulk_term, ("fixed forest, expanded producer depths >> sqrt(S), "
                      "W >> S**(3/2), marking correction o(W/sqrt(S))" if recursive.bulk_term is not None
                      else "finite cap only: a reduction-free producer cannot satisfy the long-depth regime"), statements=members)

    if infeasible is None and capacity:
        if len(names) == 1:
            symbolic = analyze_symbolic(program, dimensions=mapping, solver=solver)
            if symbolic.cover is None:
                refusals.extend(ProofRefusal("coordinate cover", names, r) for r in symbolic.reasons)
                refusals.append(ProofRefusal("extent cover", names, "requires a certified coordinate cover"))
            else:
                offer("coordinate cover", program.work, symbolic.finite_bound(capacity), symbolic,
                      symbolic.term, "continuous unsaturated cap, before finite phase correction")
                extent = derive("extent cover", analyze_extents, solver=solver)
                if extent is not None:
                    bound = extent.finite_bound(capacity)
                    offer("extent cover", program.work, bound.phase, extent, extent.term(bound.witness),
                          "unsaturated branch of augmented cover; see its extent conditions", bound)
            roles = derive("version roles", analyze_projections, solver=solver)
            if roles is not None:
                for candidate, count in zip(roles.candidates, roles.finite_bounds(capacity), strict=True):
                    offer("version roles: "+candidate.kind, int(candidate.work.evaluate(roles.values)),
                          count, roles, candidate.term, "unsaturated role cap before finalization and phase corrections", candidate)
        else:
            offer_forest(names)
        groups = candidate_groups(program) if all_groups else tuple((name,) for name in names)
        for group in groups:
            if all_groups and group != names:
                offer_forest(group)
            proof = certify_group(program, group, capacity, solver=solver)
            for reason in proof.reasons:
                refusals.append(ProofRefusal("group cover", group, reason))
            for count in proof.counts:
                offer("group cover", proof.work, count, proof, statements=group)
            for method, count in (("mixed supply",proof.mixed),("phase-local supply",proof.phase_local)):
                if count is not None:
                    offer(method, proof.work, count, proof, statements=group)
    return ProofSelection(program, capacity, "ordered native", permitted, compulsory,
                          tuple(candidates), tuple(refusals), infeasible)


def _ordered_proofs(program,capacity,*,vertex,dimensions,solver,all_groups,exact_compulsory):
    """Select single-statement caps under the explicitly chosen execution contract."""
    mapping = dict(dimension_map(program,dimensions))
    candidates,refusals = [],[]
    names = tuple(program.statements)
    floor = program.compulsory_floor()
    infeasible = None
    if exact_compulsory:
        ledger = compile_versions(program)
        floor = ledger.compulsory
        for point,record in ledger.records.items():
            versions = tuple(dict.fromkeys((*[v for v in record.reads if v is not None],record.output)))
            words = tuple(v.word for v in versions) if vertex else tuple(dict.fromkeys(v.word for v in versions))
            if len(words)>capacity:
                infeasible = CapacityWitness(point,words,versions if vertex else ())
                break
    if all_groups:
        refusals.append(ProofRefusal("ordered group cover",names,"multiwriter group supply is not yet certified"))
    if not exact_compulsory:
        refusals.append(ProofRefusal("exact version ledger",names,"not requested; use individual-image floor and no exact capacity witness"))
    if infeasible is None and capacity:
        for name in names:
            methods = [("address union",analyze_vertex_projections,dict(solver=solver))]
            if vertex:
                methods.insert(0,("first-terminal roles",analyze_vertex_terminal_roles,{}))
            elif capacity>=3:
                methods.insert(0,("strict ordered roles",analyze_ordered_projections,{}))
            for method,analyzer,parameters in methods:
                try:
                    proof = analyzer(program,name,dimensions=mapping,**parameters)
                except UnsupportedProof as exc:
                    refusals.append(ProofRefusal(method,(name,),str(exc)))
                    continue
                for witness,count in zip(proof.candidates,proof.finite_bounds(capacity,exact_compulsory=exact_compulsory),strict=True):
                    if count.compulsory!=floor:
                        raise ValueError("ordered proof disagrees with compulsory floor")
                    values = {symbol:program.extents[a] for a,symbol in proof.dimensions}
                    work = int(witness.work.evaluate(values))
                    candidates.append(ProofCandidate(method+": "+witness.kind,(name,),work,count,proof,
                                     witness.term,"unsaturated cap before phase and lineage corrections",witness))
    return ProofSelection(program,capacity,"fixed CDAG vertices" if vertex else "strict physical ordered versions",
                          frozenset(),floor,tuple(candidates),tuple(refusals),infeasible,exact_compulsory)


def _sweep_proofs(program: RepeatedAssignments, capacity: int) -> ProofSelection:
    """Retain the stencil's boundary-corrected counted volume and budget witness."""
    names = tuple(next(iter(p.statements)) for p in program.period)
    candidates, refusals = [], []
    exact = True
    try:
        reads,writes,_ = sweep_memory(program).specialize()
        compulsory = reads+writes
    except UnsupportedProof as exc:
        compulsory = 0
        exact = False
        refusals.append(ProofRefusal("sweep compulsory ledger", names, str(exc)))
    infeasible = _capacity_witness(program,capacity)
    if infeasible is None and capacity:
        try:
            proof = analyze_space_time(program)
        except UnsupportedProof as exc:
            refusals.append(ProofRefusal("space-time", names, str(exc)))
        else:
            bound = proof.finite_bound(capacity)
            if bound.count.compulsory != compulsory:
                raise ValueError("space-time count disagrees with the compulsory floor")
            candidates.append(ProofCandidate("space-time", names, bound.bulk_work, bound.count, proof,
                                             proof.term, "bulk regime; boundary and last-phase corrections excluded", bound))
    return ProofSelection(program, capacity, "ordered physical sweeps", frozenset(), compulsory,
                          tuple(candidates), tuple(refusals), infeasible,exact)

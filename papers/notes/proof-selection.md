# A7/A8: select native certificates without proposing schedules

The new proof-only entry point is `analyze_certified`. It binds a
Program (or separately a RepeatedAssignments declaration), a capacity
and resolved native recomputation permissions. It does **not** replace
the existing `analyze_io` report or the DaCe reference. No schedule
candidate is constructed and no statement order is replayed.

Each ProofCandidate has a method, counted statements and volume,
finite PhaseBound (including scope and marking corrections), and its
original certificate. For extent/version/space-time candidates the
specific finite witness is retained as well. A continuous SymbolicTerm
and its regime, when available, are separate fields; the selector
never uses them to compare finite bounds. In particular a stencil's
candidate work is the boundary-corrected bulk volume, not its entire
symbolic iteration volume.

The selection takes the maximum of the compulsory floor and all
finite terms whose Scope covers the resolved permission set. It never
sums bounds that can share traffic. A phase-local premise or a
compute-once candidate under a rule permitting that tensor to repeat
is inapplicable, not invalid mathematics. Ties retain the first
candidate in derivation order; a tie with the floor claims the floor.

A structural UnsupportedProof (a ValueError subtype for compatibility)
is recorded with a reason. Other exceptions, including a mismatched
certificate or an invalid dimension alias, propagate rather than
silently returning a weaker estimate. CapacityWitness identifies an
actual mandatory update that does not fit; lack of a proof rule is
not a witness of infeasibility. If the unsupported sweep interval
ledger cannot derive a compulsory count, report the trivial zero
floor with its refusal, not an invented ledger.

## Families and cost

- Dedicated fresh coordinate, extent, in-place role, product
  forest (strict and recursive), and 1D space-time proof rules.
- Existing per-statement group covers, reduction-free mixed supply
  and conditional phase-local supply. Their derivation and structural
  guards now live in `_group_proofs.py`, shared with the old report.
- `all_groups=True` enumerates the existing connected SDG groups in
  addition to singletons. Default to singletons so arbitrary-depth
  forests need not enumerate every connected subgroup. Each proper connected group is also tried using the forest rules,
  with both expanded and protected intermediate imports where relevant.
  All candidates bound the original complete trace. For an explicit
  subset (including disconnected shared-input siblings), use the joint
  proof APIs with `statements=...`; automatic enumeration currently
  follows directed producer/consumer edges only.
- For RepeatedAssignments accept only the physical sweep contract;
  recomputation permission requests are refused. Retain the existing
  finite budget choice and boundary correction. General vertex replay
  is a separate, still-open model.

## Evidence and next steps

    from deinsum import analyze_certified, three_mm
    p = three_mm(8, 8, 8, 8, 8)
    mixed = analyze_certified(p, 8)
    strict = analyze_certified(p, 8, recomputation=False)
    assert (mixed.lower_bound, mixed.selected.method) == (722, "recursive supply")
    assert (strict.lower_bound, strict.selected.method) == (994, "joint compute-once")

Existing MTTKRP legacy group counts agree at the same capacity and
permissions. Its conditional phase-local count is explicitly excluded
from both unconditional selections. The 1D Jacobi finite witness
retains bulk width 60, 12000 counted updates and 1330 words at S=10
for N=102,T=100, rather than selecting its unsaturated asymptote.
Tests also exercise an extent witness, LU version roles, invalid
dimensions, a failed certificate, unsupported sweep geometry and
a genuinely infeasible capacity.

Subgroup views preserve external consumers and intermediate marking
semantics. In the three-product chain with X reducing an axis present in only one factor (extent one),
only Y,C form a supported coordinate-product pair. At N=S=8 the
protected-import certificate gives 532 under X-once, Y-repeat; strict
gives 620. With X-repeat allowed, neither applies, and the expanded
support is refused. Next: generalize beyond incidence forests and
half-covered binary coordinate forests, and to versioned writers.
Consolidate the report selection and proof-only interface only after
these contracts stabilize; keep the schedule generator as a consumer
of validated candidate data, not an input to the proof.

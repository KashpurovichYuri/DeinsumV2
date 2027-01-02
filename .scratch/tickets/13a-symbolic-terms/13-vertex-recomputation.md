# A9 follow-up: fixed-CDAG version-level recomputation

Use OrderedProgram's finite VersionLedger as an independent CDAG
oracle for small controls. The native strict physical model remains
distinct; do not silently relax it or change the memory convention.

## Acceptance

1. Define logical-version loads/stores/drops and vertex execution with
   a specified capacity convention (new version occupies its own
   slot, including when predecessors share the physical address).
   Permit repeated computations of prescribed vertices; retain exact
   source identity, initial/final versions and output requirements.
   Separate physical hazards from true CDAG dependencies. Name whether
   all declared updates or only output-reachable updates are required.
2. Independently replay a trace retaining two different versions of
   one address, and a trace recomputing a panel/final accumulator
   predecessor. Reject stale/missing source, invalid output, and
   under-capacity cases. Compare a physical trace lifted to this
   contract with the appropriate extra scratch/occupancy convention.
3. For each final stored vertex choose its actual causal lineage;
   distinguish selected prescribed work from repeated executions.
   Study the 2020 LU S1 intensity and S1→S2 supply lemma (Equation 7)
   under this contract, including repeated panel divisions. Never
   mark each re-creation as if it were one terminal physical write.
   Derive a finite global correction or refuse; no automatic reuse
   of the strict-phase certificate. Keep sequential and per-rank
   quantities separate.
4. Revisit full Cholesky and triangular SYRK under the two explicit
   contracts. Preserve known asymptotic corrections and distinguish
   local phase witnesses from whole-program counterexamples.
5. Use finite graph checks as an oracle for a symbolic version-source
   engine, not as the implementation of scalable mathematical
   analysis. Extend actual compulsory image unions and affine
   last-writer certificates independently of schedule construction.

Evidence: [ordered writers](../../../papers/notes/ordered-writers.md),
[2020 LU and recomputation](../../../papers/notes/recomputation-contracts.md),
[shared-factor gap](../../../papers/notes/shared-factor-gap.md).

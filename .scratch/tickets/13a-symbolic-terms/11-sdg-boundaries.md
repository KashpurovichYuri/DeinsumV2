# A7/A8: joint bounds on SDG subgroups without changing storage contracts

## Acceptance

- Represent a nonempty subset of statements as a view of the original
  Program, in declaration order. Record incoming/outgoing access edges,
  original immutable inputs, cross-group produced values, final outputs,
  intermediate destinations and touched intermediate tensors separately.
  The view is not a new executable Program; in-place edges are not
  automatically value-flow dependencies.
- Derive the strict joint cap on selected fresh matrix products forming
  an incidence forest, even if the surrounding program is unsupported.
  Charge every touched intermediate root once, including imports from
  uncounted producers; use the whole original compulsory floor. Do not
  treat an exported intermediate as a mandatory store.
- Derive recursive mixed supply for a selected forest by expanding
  imported intermediate producers into a support forest in declaration
  order. Count only selected work and selected roots of selected
  intermediate destinations. Outside-support immutable inputs and
  global final outputs have ordinary charges. No marks are needed for
  expanded support-only intermediate roots. Alternatively mark external
  imported intermediate creations once under an explicit boundary
  compute-once premise; refuse unsupported support or in-place roles.
- Retain whole-program APIs and results. With explicit connected-group
  search, enumerate and select subgroup proofs under their own scope;
  no sum of overlapping bounds. Test full-trace causal provenance,
  exported values, imported local supply, marks, support cycles,
  unsupported producers and compute-once permission checks.
- Record the architectural separation between mathematical phase
  reference boxes, physical integer tile proposals, executable plans,
  and independent replay. Do not use a phase budget X as available
  capacity S, or label a mathematical equality box a runnable tile.

See [recursive supply](../../../papers/notes/recursive-supply.md)
and [proof selection](../../../papers/notes/proof-selection.md).

## Implementation and remaining work

- Original-program StatementGroup and strict/recursive subgroup certificates.
- Connected subgroup proof selection (opt-in) and legacy mutable-read and
  supply-map refusals. No arbitrary SDG accounting or multiwriter proof.
- The [tiling architecture](../../../papers/notes/tiling-architecture.md)
  specifies the B1–B3 interfaces; `propose_tile_seeds` is the implemented
  single-statement geometry adapter, not a physical schedule planner.

Validation: `python -m unittest tests.test_graphs tests.test_joint_products
tests.test_proofs tests.test_tiling` (run with package installed).
The whole-program audit tests use actual checkpoints, repeated producer
lineages, imported boundaries with and without a compute-once premise,
and exported fan-out. Validation on this change: fast tier 665 passed, focused graph/joint/selector/
tile/README checks 40 passed, and the Table 2 symbolic comparison gave
8 algebraic matches, 2 known weaker bounds and zero unexpected
differences. The full extended tier was not rerun; no schedule-search
algorithms changed. Next: [ordered writers](12-ordered-writers.md)
and exact LU and Cholesky declarations, then extend the proof and
tile-policy families.

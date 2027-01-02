# A6 pilot: shared-budget matrix product paths

Implemented first narrow joint cap: recognize two or three fresh
rectangular matrix products whose projection triples form a path
sharing only intermediates. Derive the work as member-volume sum,
not a merged nest. Prove the cap by Loomis–Whitney and AM–GM; charge
intermediate creations once and check finite bounds against replay.

Evidence: [proof](../../../papers/notes/joint-products.md) and
[test](../../../tests/test_joint_products.py). This pilot is strict
compute-once, not general SOAP Theorem 1. Next compare identical
declarations under recomputation, find sound supply-class caps,
derive candidate enumeration/scope rules and integrate proof
selection with analyze_io. Do not sum overlapping group bounds.

Follow-up: [mixed supply](../../../papers/notes/joint-mixed-supply.md)
now covers a shallow product graph under native recomputation using
selected causal lineage marks and complete local reduction depths.
The left-associated 3MM and deeper forests now have a [recursive proof](09-recursive-supply.md);
[typed proof selection](10-proof-selection.md) combines applicable finite candidates.
The wider vertex contract and general SDG subgraph composition remain open.

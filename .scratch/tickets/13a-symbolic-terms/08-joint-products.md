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

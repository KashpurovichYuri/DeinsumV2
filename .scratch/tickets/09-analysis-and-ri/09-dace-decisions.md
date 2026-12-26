# 09/09: Trace DaCe from an einsum to rank-local communication

**What to build:** Extend [08/02's decisions](../08-analyze-io/02-projections-and-tile.md)
into a reusable, source-linked comparison before settling new interfaces.
[Spec 09](../../specs/09-analysis-and-ri.md#upstream-comparison).

**Blocked by:** None.

**Status:** ready-for-agent (refocused on 2026-12-26).

**Refocused 2026-12-26.** This is the engine plan's reading R2, with [2MM and RI-TK as the examples](../../plans/soap-engine.md#tickets). It is to be rewritten from the plan.

- [ ] For each row below, trace one example at the [pin](https://github.com/spcl/dace/tree/7688e07e522aaeeae91d216bd856d3fcfa2b9a97/dace/transformation/estimator/soap). Record **adopt**, **adapt** or **replace**, precise source, observed behavior, changed assumptions and a check. Distinguish code inspection from executed evidence.

| Mechanism | Question to settle |
|---|---|
| `einsum_to_sdfg.sdfg_gen` | Who chooses the path and when do repeated operands preserve identity? |
| `sdg.recursive_SDG_subgraphing`, `calculate_IO_of_SDG` | Which dependences constrain merges? Can projected data or transfers overlap? |
| `SoapStatement.solve`, `IOAnalysisSubgraph` | What is returned directly, asked of a solver, simplified, or independently checkable? |
| `create_schedule` | Which sides are ranked at the sample `Ss=100`, how are ties handled, and what remains a symbolic shape? |
| `init_decomposition` | How are memory-dependent and independent choices, rounding and idle ranks handled? |
| `get_data_decomposition` | How do rank coordinates project to demand, overlap and local ranges? Which initial owners are actually specified? |
| `deinsum.deinsum` | When are process subgrids, Reduce, Redistribute, Bcast and Allreduce emitted? What is only a template? |

- [ ] Separate the stock capture's parameters from the public generator's sampled ranks `1,2,4,8`, sizes and `Ss=1024`. Record effective settings rather than inferring a run from defaults.
- [ ] Link controls and unresolved questions to U1–U4. Explain consequences for work caps, candidate construction and independent replay. Revisit each decision when that feature lands.

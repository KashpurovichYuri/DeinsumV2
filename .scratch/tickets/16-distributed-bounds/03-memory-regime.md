# 16/03 · PAR-08: Establish the memory-dependent regime

**What to build:** Determine where an automatic memory-dependent lower
bound and construction can be matched to [Deinsum §IV-E](../../specs/16-distributed-bounds.md#par-08--compare-with-deinsum-iv-e).

**Blocked by:** [PAR-06](../12-schedules/09-attainment.md), [10/05](../10-native-soap/05-comparison.md).

**Status:** ready-for-agent · research

- [ ] Reconcile the paper's displayed optimization, the pinned four-term request, the open response and native derivation. Identify work unit, processor regime, memory level, balance, arithmetic, reuse and communication metric explicitly.
- [ ] Prove the translation to physical traffic where justified, including entry data, partial phases, incoming products, ownership and any finite corrections. Test a one-rank countercheck and changing local memory at fixed dimensions.
- [ ] For any claimed tight regime provide the corresponding legal construction, symbolic count and small independent replay. Record gaps, counterexamples and unresolved assumptions. No theorem is inferred from reproducing a formula.

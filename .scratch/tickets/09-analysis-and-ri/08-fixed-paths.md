# 09/08: U2 — isolate path, grouping and solver effects

**What to build:** Compare U1 with supplied T, TJ and TK paths under the
[same logical accesses](../../specs/09-analysis-and-ri.md#benchmark-contract).

**Blocked by:** [09/05](05-reference.md), [09/07](07-upstream-paths.md).

**Status:** parked on 2026-12-26; before that, ready-for-agent

**Parked 2026-12-26.** The RI pilot waits for the [engine plan's](../../plans/soap-engine.md) fundamentals; this ticket keeps its path and reopens with it.

- [ ] Supply an explicit SDFG when necessary, preserving one G and one H. Check numerical components against the pilot before interpreting costs. Label any external scaling or layout adaptation.
- [ ] Hold graph and responder fixed in turn. Compare projections, work, candidate groups, selected groups, requests, direct returns, replies, streaming and available decomposition data. Identify changes that cannot be isolated.
- [ ] Record fixed-path successes and minimal failures even if U1 failed. Link source, logs, provenance and unsupported requests for [10](../../specs/10-native-soap.md). Defer the connected signed graph to U3.

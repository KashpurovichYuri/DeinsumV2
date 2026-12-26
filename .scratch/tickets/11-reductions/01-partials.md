# 11/01: Verify a split reduction term by term

**What to build:** Replay the same sum under three explicit
[arithmetic contracts](../../specs/11-reductions.md).

**Blocked by:** [09/14](../09-analysis-and-ri/14-proof-selection.md).

**Status:** ready-for-agent (moved forward on 2026-12-26; rewritten from the plan first).

**Moved forward 2026-12-26.** The least permission [SOAP's class](../../plans/soap-engine.md) needs precedes the chain work; the blocker above is re-pointed from 09/14, which is absorbed. It is to be rewritten from the plan.

- [ ] Preserve the ordered interface and results. Accept a contiguous parenthesization only with suitable permission and a noncontiguous split only when permutation is also allowed.
- [ ] Check typed identities, operand availability, complete disjoint leaves, merge work, live partials, capacity and final storage. Reject missing, duplicated, stale and cross-output terms even for zero inputs.
- [ ] Demonstrate a rounding-sensitive difference and reject an out-of-scope bound. Retain the original tests of ordered replay.

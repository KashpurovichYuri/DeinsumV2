# 12/01: Compare ordered, stored and streamed candidates

**What to build:** Generate a small ordered family with explicit residency
choices and a checked cost. [Spec 12](../../specs/12-schedules.md#sequential-construction).

**Blocked by:** [10/04](../10-native-soap/04-finite.md), [RI-04](../09-ri-sequences/04-replay-the-transformed-algorithms.md), [11/03](../11-reductions/03-signed-output.md).

**Status:** ready-for-agent (re-pointed on 2026-12-26).

**Re-pointed 2026-12-26.** This becomes the engine plan's [tiles to legal schedules](../../plans/soap-engine.md#tickets); its RI blockers are parked and it is rewritten from the plan.

- [ ] Preserve the materialized fallback. Exercise tiling, legal interchange, fusion, edge blocks and storage versus streaming of H. Count temporary words and actual final stores.
- [ ] Replay checked candidates on signed small MTTKRP and RI inputs. Reject a changed reduction order or an unpermitted repeated intermediate.
- [ ] Cross-check structured cost formulas with scalar replay on divisible and ragged cases. Report family limits, peak failures and measured versus modeled quantities.

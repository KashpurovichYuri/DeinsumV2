# 09/06: U0 — reproduce the pinned controls

**What to build:** A fresh attested control comparison before introducing
RI cases. [Upstream protocol](../../specs/09-analysis-and-ri.md#upstream-comparison)
· [capture instructions](../../../repro/upstream-soap/README.md).

**Blocked by:** None.

**Status:** ready-for-agent (refocused on 2026-12-26).

**Refocused 2026-12-26.** This is the engine plan's capture R1, [2MM, the §II chain and RI-TK](../../plans/soap-engine.md#tickets) beside the three controls. It is to be rewritten from the plan.

- [ ] Use a clean harness checkout, clean pinned DaCe and the isolated Python 3.10 environment. Run its suite and capture GEMM, fusion and MTTKRP with the open responder in fresh destinations.
- [ ] Compare versions, path, groups, direct returns, requests, replies, `Q`, tiles and effective decomposition parameters with the stored controls. Account for each delta. Preserve originals.
- [ ] Link raw outputs, summaries, commands, attestation and test results. Label responder-supplied results and any failure stage. Do not treat the one-rank capture as a distributed experiment.

# RI-02: Prove, report and attain the RI-TJ threshold

**What to build:** For the transformed Coulomb sequence, the least capacity at which compulsory traffic is attainable: proved by a cut, attained by an order that replays, and reported through the same call with a certificate of plain data.

**Spec:** [RI controls and proposed cut](../../specs/09-ri-sequences.md#residence-arguments-to-review)

**Blocked by:** [01 — Declare the six RI sequences](01-declare-the-six-sequences.md).

**Status:** parked on 2026-12-26; before that, blocked by 01.

**Parked 2026-12-26.** RI waits for the [engine plan's](../../plans/soap-engine.md) fundamentals. This ticket keeps its path and reopens when they land; RI-TK already runs through the engine as a control.

- [ ] Prove or correct `M+2` when `P=1`, `2M+2` when `P=2` and `3M+1` when `P≥3`, under the strict rule. `report.threshold` names the rule, cut and reason each word is resident there. Include a unit AO extent. [09/12](../09-analysis-and-ri/12-permitted-threshold.md) examines permission separately.
- [ ] The p-slab order is offered as a candidate and replays at the threshold to the floor `PM+2M` with the right numbers, peaking at the threshold: 10 words at `(N_AO,P)=(2,2)`; 13, 28, 49 and 193 at `(2,3)`, `(3,3)`, `(4,5)` and `(8,8)`. One word fewer refuses it.
- [ ] The tiny exact search agrees: 10, 13 and 13 words at two AOs and `P=2, 3, 4`, and 20 at three AOs and `P=2`.
- [ ] At a capacity below the threshold the report says the floor is not attainable there and claims no more than it can prove. A threshold under permission is reported only if proved, because `V[p]` has a reader per output.
- [ ] The cut argument is written in the note with its rule, and the review checks it against the certificate's data.

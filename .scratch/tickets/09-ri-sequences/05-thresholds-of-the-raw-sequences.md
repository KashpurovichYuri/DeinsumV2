# RI-05: Prove, report and attain the raw sequences' thresholds

**What to build:** The threshold result for the raw Coulomb, exchange and combined sequences, and the comparison of each raw sequence with its transformed counterpart at equal extents, so that the saving of the transform appears in words.

**Spec:** [RI controls](../../specs/09-ri-sequences.md)

**Blocked by:** [RI-03](03-thresholds-of-ri-tk-and-ri-tjk.md) and [17 — distributed verification](../../plans/09-20.md#17--distributed-verification).

**Status:** parked on 2026-12-26; before that, deferred to stage 19.

**Parked 2026-12-26.** RI waits for the [engine plan's](../../plans/soap-engine.md) fundamentals. This ticket keeps its path and reopens when they land; RI-TK already runs through the engine as a control.

- [ ] `report.threshold` reproduces the tiny exact thresholds: `J` needs 12, 17 and 22 words at two AOs and one occupied orbital for `P=2, 3, 4`, and 22 at three AOs and `P=2`; `K` needs 8, 11, 13 and 11 at the same four points; `JK` needs 12 at `2, 2, 1`.
- [ ] Prove or correct `PM+P+2` for `J`: the first completed `W` needs every `V` complete, so at compulsory traffic all integrals are resident before the **first** J update. Justify any additional simultaneous words.
- [ ] For each raw sequence an offered order replays at the threshold to the floor with the right numbers: 20, 29 and 40 for `J`; 18, 27, 38 and 34 for `K`; 30 for `JK`.
- [ ] For `JK` the offered order attains the floor and peaks above `PM`, because no order independent of `P` attains compulsory traffic: the first update of `J` needs every integral read with its `J` use pending. Measured: 720 words at `(8,8,2)`, 512 of them integrals, and 1,568 at `(8,16,2)`.
- [ ] A raw sequence and its transformed counterpart are reported side by side at equal extents: `J` against `TJ`, `K` against `TK`, `JK` against `TJK`, each with its floor, its capacity term and its threshold.
- [ ] The report states which thresholds hold under the strict rule only.

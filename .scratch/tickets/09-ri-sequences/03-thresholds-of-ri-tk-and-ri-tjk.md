# 03: Prove, report and attain the RI-TK and RI-TJK thresholds

**What to build:** The same threshold result for the transformed exchange sequence and for the transformed combined sequence, which shares its input between the two builds: a certificate of plain data, an order that attains the floor, and the tiny search as oracle.

**Spec:** [09 — RI contraction sequences](../../specs/09-ri-sequences.md)

**Blocked by:** [02 — Prove, report and attain the RI-TJ threshold](02-threshold-of-ri-tj.md).

**Status:** blocked by 02.

- [ ] `report.threshold` reproduces the tiny exact thresholds: `TK` needs 6, 8 and 9 words at two AOs and one occupied orbital for `P=2, 3, 4`, and 8 at three AOs and `P=2`; `TJK` needs 11 words at `2, 2, 1`. A general formula is stated where a cut proves it and named unproved otherwise.
- [ ] An offered order replays at each threshold to the floor with the right numbers: 14, 18, 22 and 30 for `TK`, 22 for `TJK`.
- [ ] In `TJK` the shared input `F` is charged once to the phase budget and each group's work cap is the sum of its members' caps, as [08/03](../08-analyze-io/03-statement-groups.md) decided; the report shows it.
- [ ] Below each threshold the report claims only what is proved, and each proof is a rule checked on the declaration, never a recognized name.
- [ ] The second sequence reuses the first's certificate machinery without a branch on the variant: the property that makes a threshold provable is stated once and checked on both.

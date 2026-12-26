# RI-03: Prove, report and attain the RI-TK and RI-TJK thresholds

**What to build:** The same threshold result for the transformed exchange sequence and for the transformed combined sequence, which shares its input between the two builds: a certificate of plain data, an order that attains the floor, and the tiny search as oracle.

**Spec:** [RI controls](../../specs/09-ri-sequences.md)

**Blocked by:** [02 — Prove, report and attain the RI-TJ threshold](02-threshold-of-ri-tj.md).

**Status:** parked on 2026-12-26; before that, blocked by 02.

**Parked 2026-12-26.** RI waits for the [engine plan's](../../plans/soap-engine.md) fundamentals. This ticket keeps its path and reopens when they land; RI-TK already runs through the engine as a control.

- [ ] `report.threshold` reproduces the tiny exact thresholds: `TK` needs 6, 8 and 9 words at two AOs and one occupied orbital for `P=2, 3, 4`, and 8 at three AOs and `P=2`; `TJK` needs 11 words at `2, 2, 1`. A general formula is stated where a cut proves it and named unproved otherwise.
- [ ] An offered order replays at each threshold to the floor with the right numbers: 14, 18, 22 and 30 for `TK`, 22 for `TJK`.
- [ ] In `TJK` the shared input `F` is charged once to the phase budget and each group's work cap is the sum of its members' caps, as [08/03](../08-analyze-io/03-statement-groups.md) decided; the report shows it.
- [ ] Below each threshold the report claims only what is proved, and each proof is a rule checked on the declaration, never a recognized name.
- [ ] The second sequence reuses the first's certificate machinery without a branch on the variant: the property that makes a threshold provable is stated once and checked on both.
- [ ] Two structured orders are offered for `TJK`, one interleaving the builds slab by slab and one running them one after the other. Each replays to the floor with the right numbers and peaks where the spec's closed forms say, on a grid with points on both sides of `N_AO=2N_occ−1` and of the crossover at `P=4`: `4M+(2N_occ−1)N_AO+1` from `P=3` for the interleaved order and `PM+max(M+2,(2N_occ−1)N_AO+1)` for the separated one, in particular 77, 77 and 281 against 66, 146 and 578 at `(4,3,2)`, `(4,8,2)` and `(8,8,2)`.
- [ ] The interleaved order is refused as out of order when the last exchange statement is declared with `o` outermost and `N_occ≥2`, and replays at `N_occ=1`: the declared reduction order is what makes the locality legal.
- [ ] Neither structured order's peak is reported as the threshold: at `2, 2, 1` the order that attains the floor in 11 words is another one, where the separated order needs 14.
- [ ] Name the two observable diagnostic outputs. Report no threshold for `J − K` or for the Fock build from this evidence. Each needs its own [arithmetic and liveness check](../../specs/11-reductions.md).

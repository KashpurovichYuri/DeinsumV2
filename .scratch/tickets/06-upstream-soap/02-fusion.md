# 02: Reproduce the upstream fusion comparison

**What to build:** A comparison of separate and grouped statements for the fixed two-statement program in [spec 06](../../specs/06-upstream-soap.md).

**Spec:** [06 — Upstream SOAP](../../specs/06-upstream-soap.md)

**Blocked by:** [01 — Reproduce upstream GEMM](01-gemm.md) for the pinned environment and result capture.

**Status:** verified recapture committed in `1b592be`: [record](../../../repro/upstream-soap/observed/fusion-open/fusion.json) · [summary](../../../repro/upstream-soap/observed/fusion-open/summary.md) · [log](../../../repro/upstream-soap/observed/fusion-open/fusion.log). [06/04](04-close-remote-evidence.md) holds the verification.

**Evidence:** produced on `host01` on 2026-12-16 by `cd repro/upstream-soap && ./run.sh --example fusion --solver open --out observed/fusion-open`, from harness commit `8dd6913` with a clean tree, `build/dace` at the pin and hash seed 0. Two path attempts are recorded: equal extents build the other program (`v*w` first, `j,k->jk -> jk,ijk->i`), and `(I,J,K) = (4,4,64)` gives ours, `ijk,k->ij -> ij,j->i`.

Five solve calls returned directly at constant intensity, with no exchange and no tile; the decomposition of each selected group says so. The intermediate `h` (`out0`, access `i*j`) is produced by `out0_1`, whose accumulator enters that statement through a write-conflict edge (`out0_0 → out0_1`, as for GEMM), and flows from `out0_1` into `out1_1` as an operand through a plain edge. Required data is `i*j*k + i*j` for `h` alone, `i*j + i + j` for `y` alone, and only `i*j*k` for the fused group, where `h` is produced and consumed inside. Upstream's `simplify_dom_size` keeps only the monomials within one degree of the highest, so the operand `v` (`k`) drops out of `h`'s sum and `v`, `w`, `y` and `h` drop out of the fused group's. Separate groups were selected (`out1_1`, `out0_1`) with total `S0*S1*(S2 + 1)`, although the fused candidate had `Q = S0*S1*S2`: upstream compares groups at the current node, not totals of complete partitions.

The five direct returns gave intensity one without a solver reply. There is no requirement to store `h` just because the two statements were selected separately. At size eight the selected expression evaluates to 576; immediate consumption at `S=19` replays at 528 reads + 8 writes = 536. This rules out using that selected expression as a finite all-orders lower bound in our model. Nor does the fused candidate's `Q = IJK` carry over to ordered scalar interleavings: it omits `v`, `w`, `y` and the intermediate's residence, whereas an interleaving keeps `h` in fast memory at a cost in capacity or stores and reloads it. The independent count to check any proposed sequential bound against is the tiny optimum of 14 transfers at six words ([`tests/test_fusion.py`](../../../tests/test_fusion.py)); the package already checks its fusion bound against that witness at the six-word threshold ([`tests/test_bounds.py`](../../../tests/test_bounds.py), `test_bound_does_not_exceed_replayed_traffic_at_the_exact_threshold`). A grouping never describes that witness, since it is not a scalar execution order.

- [x] Supply the reproducible input and command. Record candidate and selected groups, actual expressions, solver exchange or direct return, costs and any tiles. Identify how the intermediate enters or leaves each group.
- [x] Explain which arguments carry over to ordered scalar interleavings. Compare against the independent 14-transfer witness at six words without interpreting a grouping as a scalar execution order.

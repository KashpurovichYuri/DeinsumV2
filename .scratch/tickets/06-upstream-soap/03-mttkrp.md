# 03: Reproduce upstream MTTKRP on the fixed product path

**What to build:** A rerunnable comparison of upstream's grouped MTTKRP optimization, Deinsum Fig. 4, and the sequential proofs in [spec 06](../../specs/06-upstream-soap.md).

**Spec:** [06 — Upstream SOAP](../../specs/06-upstream-soap.md)

**Blocked by:** [01 — Reproduce upstream GEMM](01-gemm.md) for the pinned environment and result capture.

**Status:** verified recapture committed in `c863d98`: [record](../../../repro/upstream-soap/observed/mttkrp-open/mttkrp.json) · [summary](../../../repro/upstream-soap/observed/mttkrp-open/summary.md) · [log](../../../repro/upstream-soap/observed/mttkrp-open/mttkrp.log). [06/04](04-close-remote-evidence.md) holds the verification.

**Evidence:** produced on `host01` on 2026-12-15 by `cd repro/upstream-soap && ./run.sh --example mttkrp --solver open --out observed/mttkrp-open`, from harness commit `a88525b` with a clean tree and `build/dace` at the pin. The one path attempt, at extents eight, gives ours: `kl,jl->klj -> ijk,klj->il`, the same contractions as `jl,kl->jkl` then `ijk,jkl->il`. Four exchanges with three distinct requests: the product `x` alone (`j*l + k*l;j*k*l`, `rho = S`), the consumer `u` alone solved twice (`i*j*k + i*l + j*k*l;i*j*k*l`, `rho = sqrt(S)/2`), and the fused group (`i*j*k + i*l + j*l + k*l;i*j*k*l`, `rho = S^(2/3)/3`). The open solver answered each and passed its numerical check.

The fused request includes `i*l`, the output projection that Deinsum §IV-E's printed constraint omits; the run settles that it is present. With the open reply DaCe selected the fused group `out1_1;out0_1`, reports `3IJKL/S^(2/3)`, proposes the inner tile `(S^(1/3), S^(1/3), S^(1/3), S^(2/3)/2)`, which is `(2, streaming j, 2, 2)` at eight words, and assigns one process the whole local domain `8⁴`. None of that is a replay of the ordered scalar program. Use this group and tile as the design reference for [07's hand comparison](../07-recomputation/02-hand-schedules.md), keeping incoming products and strict reduction order explicit.

What survives a phase cut across consumers of one product: the incidence of the four projections and their cover, `(2/3, 1/3, 1/3, 1/3)` with `X = 5S/2`, hold for consumers whose product was made in the phase. Products available at entry or loaded from slow memory still need their own bound, or the charge for creating each product once with three projections and the marks corrected back to traffic, which is what the package's `three_projection_bound` does. At all extents eight and `S=8`, the two reference proofs of [note 3](../../../papers/notes/mttkrp.pdf) give 1,488 and 2,368 at `X=20`; only the latter, the three-projection form the package implements, gives 2,464 at `X=24` ([`tests/test_bounds.py`](../../../tests/test_bounds.py)). The sequential proof still required is the four-projection argument under ordered reductions, no recomputation, empty initial memory and mandatory final stores; it belongs to [07/03](../07-recomputation/03-phase-proofs.md).

- [x] Verify the actual producer–consumer path and record the command, groups, work, data budget, solver exchange or direct return, cost and proposed dimensions. Determine from the run whether the output projection is present.
- [x] Explain which results survive a phase cut across consumers of one product. Compare the sequential bounds 1,488 and 2,368 at `S=8, X=20`, then 2,464 at `X=24`. Link the observations and identify any sequential proof still required.

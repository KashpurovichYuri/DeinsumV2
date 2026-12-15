# 01: Reproduce upstream GEMM

**What to build:** A rerunnable GEMM calculation at the pinned revision in [spec 06](../../specs/06-upstream-soap.md), establishing the environment and how to capture upstream analysis for the other two examples.

**Spec:** [06 — Upstream SOAP](../../specs/06-upstream-soap.md)

**Blocked by:** None.

**Status:** verified recapture committed in `c863d98`: [record](../../../repro/upstream-soap/observed/gemm-open/gemm.json) · [summary](../../../repro/upstream-soap/observed/gemm-open/summary.md) · [log](../../../repro/upstream-soap/observed/gemm-open/gemm.log). [06/04](04-close-remote-evidence.md) holds the verification.

**Evidence:** produced on `host01` on 2026-12-15 through Slurm (`srun -p RocmDesmos -w host01`) by `cd repro/upstream-soap && ./run.sh --example gemm --solver open --out observed/gemm-open`, from harness commit `a88525b` with a clean tree and `build/dace` at the pin; the record attests both. The [remote instructions](../../../repro/upstream-soap/README.md#run-it-on-a-remote-server) fetch the pinned revision with Git. The preliminary record of 2026-12-14 is superseded: it attested no checkout and showed no variables on the first solve. The development-machine preflight is retired and remains only in the history of commit `6ea5e70`.

DaCe selected the single group `out0_1`. Its request was `i*j + i*k + j*k;i*j*k`; the `i*j` term is the accumulator projection (the graph records a write-conflict reduction edge from `out0_0`). Half weight on each projection covers each iteration index exactly once. The open solver returned `rho = sqrt(S)/2` at continuous budget `X = 3*S`; DaCe used the reply to report `Q = 2*S0*S1*S2/sqrt(Ss)`, with `(S0,S1,S2) = (i,k,j)` extents. Reuse the projection argument. To bound finite sequential traffic one must also account for phase boundaries, free accumulator initialization and final stores. At size eight and `S=8`, the independent sequential bound is 368 words and the tiled replay costs 576; the symbolic tile does not establish an attaining schedule.

- [x] Keep the script, environment file and observed records under `repro/upstream-soap/`, runnable from a clean clone on a remote server.
- [x] Record revision, dependencies, invocation and input. Record the observed statement group, required-data and work expressions, direct-return branch or solver exchange naming the solver that answered, intensity, I/O bound and any tile.
- [x] Map the symbols, accumulator treatment and capacity assumptions to sequential GEMM. Distinguish upstream results from the local eight-by-eight reference at `S=8`: bound 368, tiled replay 576. Identify what can be reused.

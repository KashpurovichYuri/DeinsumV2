# 01: Reproduce upstream GEMM

**What to build:** A rerunnable GEMM calculation at the pinned revision in [spec 06](../../specs/06-upstream-soap.md), establishing the environment and how to capture upstream analysis for the other two examples.

**Spec:** [06 — Upstream SOAP](../../specs/06-upstream-soap.md)

**Blocked by:** None.

**Status:** the remote open-solver analysis returned and is committed: [record](../../../repro/upstream-soap/observed/gemm-open/gemm.json) · [summary](../../../repro/upstream-soap/observed/gemm-open/summary.md) · [log](../../../repro/upstream-soap/observed/gemm-open/gemm.log). It is preliminary: it precedes the recorder's `variables` fix and attests no checkout. [06/04](04-close-remote-evidence.md) replaces it with a verified recapture.

**Evidence:** produced on `host01` on 2026-12-14 with the open solver, in a separate run into `observed/gemm-open`; the record predates the invocation provenance of 06/04. The [remote instructions](../../../repro/upstream-soap/README.md#run-it-on-a-remote-server) fetch the pinned revision with Git. A development-machine preflight had used Python 3.10 and the [source archive at the pin](https://codeload.github.com/spcl/dace/tar.gz/7688e07e522aaeeae91d216bd856d3fcfa2b9a97); its record `observed/local-gemm-open/` is retired and remains in the history of commit `6ea5e70`.

DaCe selected the single group `out0_1`. Its request was `i*j + i*k + j*k;i*j*k`; the `i*j` term is the accumulator projection (the graph records a write-conflict reduction edge). Half weight on each projection covers each iteration index exactly once. The open solver returned `rho = sqrt(S)/2` at continuous budget `X = 3*S`; DaCe used the reply to report `Q = 2*S0*S1*S2/sqrt(Ss)`, with `(S0,S1,S2) = (i,k,j)` extents. Reuse the projection argument. To bound finite sequential traffic one must also account for phase boundaries, free accumulator initialization and final stores. At size eight and `S=8`, the independent sequential bound is 368 words and the tiled replay costs 576; the symbolic tile does not establish an attaining schedule.

- [ ] Keep the script, environment file and observed records under `repro/upstream-soap/`, runnable from a clean clone on a remote server.
- [x] Record revision, dependencies, invocation and input. Record the observed statement group, required-data and work expressions, direct-return branch or solver exchange naming the solver that answered, intensity, I/O bound and any tile.
- [x] Map the symbols, accumulator treatment and capacity assumptions to sequential GEMM. Distinguish upstream results from the local eight-by-eight reference at `S=8`: bound 368, tiled replay 576. Identify what can be reused.

# 01: Reproduce upstream GEMM

**What to build:** A rerunnable GEMM calculation at the pinned revision in [spec 06](../../specs/06-upstream-soap.md), establishing the environment and how to capture upstream analysis for the other two examples.

**Spec:** [06 — Upstream SOAP](../../specs/06-upstream-soap.md)

**Blocked by:** None.

**Status:** ready-for-agent

- [ ] Keep the script, environment file and observed records under `repro/upstream-soap/`, runnable from a clean clone on a remote server.
- [ ] Record revision, dependencies, invocation and input. Record the observed statement group, required-data and work expressions, direct-return branch or solver exchange naming the solver that answered, intensity, I/O bound and any tile.
- [ ] Map the symbols, accumulator treatment and capacity assumptions to sequential GEMM. Distinguish upstream results from the local eight-by-eight reference at `S=8`: bound 368, tiled replay 576. Identify what can be reused.

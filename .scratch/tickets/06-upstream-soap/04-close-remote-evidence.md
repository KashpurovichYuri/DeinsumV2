# 04: Close milestone 06 with reproducible remote evidence

**What to build:** Make the three `host01` comparisons reproducible from the committed recorder and source revisions. A reader must be able to identify exactly what DaCe computed and what answered its optimization requests.

**Spec:** [06 — Upstream SOAP](../../specs/06-upstream-soap.md#findings-and-what-we-reuse)

**Blocked by:** the initial captures for [GEMM](01-gemm.md), [fusion](02-fusion.md) and [MTTKRP](03-mttkrp.md), all available.

**Status:** ready-for-agent.

- [ ] Fix the recorder's post-solve `variables` snapshot. Test a first solve whose variables are assigned during parsing: preserve the order of the raw reply. Direct-return fusion solves need no reply or tile. Do not repair the old JSON by hand.
- [ ] Make the tested recorder revision available on the server. From a clean checkout, have the capture record the harness commit and whether its tree is clean, the upstream commit that `build/` has checked out and whether that tree is clean, the environment versions and the exact invocation, with paths relative to the repository. Run the unit tests on the server as the README says and return their output beside the records; the capture does not run them. The contents of `PIN` or the import path alone do not attest the checkouts.
- [ ] Use the [remote instructions](../../../repro/upstream-soap/README.md#run-it-on-a-remote-server). Run `./run.sh --example NAME --solver open --out DIR` separately for `gemm`, `fusion`, `mttkrp`, using **fresh** output directories. Return each JSON, worker log and summary with the provenance. Preserve existing captures until replacements are verified.
- [ ] Verify `ok`, the matching binary path, all path attempts, candidate/selected groups, branch and exchange counts, received variables, responder, numerical checks where a reply exists, and reported tiles or reason for no tile. Compare to the [observed controls](../../specs/06-upstream-soap.md#findings-and-what-we-reuse), not byte-identical logs.
- [ ] Retain the verified remote artifacts under the reproduction directory; link each example ticket to its command, evidence and sequential interpretation. Redirect local-preflight links before retiring that variant. Close 06 only with these checks complete and the lack of genuine MATLAB responses explicit.

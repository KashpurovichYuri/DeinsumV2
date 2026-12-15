# 04: Close milestone 06 with reproducible remote evidence

**What to build:** Make the three `host01` comparisons reproducible from the committed recorder and source revisions. A reader must be able to identify exactly what DaCe computed and what answered its optimization requests. Do the whole ticket on the remote server, where the pinned environment is: edit, test, capture, verify and commit there, without moving records between machines.

**Spec:** [06 — Upstream SOAP](../../specs/06-upstream-soap.md#findings-and-what-we-reuse)

**Blocked by:** the initial captures for [GEMM](01-gemm.md), [fusion](02-fusion.md) and [MTTKRP](03-mttkrp.md), all available.

**Status:** ready-for-agent, on the remote server.

- [ ] On the server, pull until this ticket is present and confirm that `git status` is clean. `build/` and the `deinsum-upstream-soap` environment come from [`bootstrap.sh`](../../../repro/upstream-soap/bootstrap.sh); if the checkout of DaCe under `build/` is missing, run it.
- [ ] Fix the recorder's post-solve `variables` snapshot. Test a first solve whose variables are assigned during parsing: preserve the order of the raw reply. Direct-return fusion solves need no reply or tile. Do not repair the old JSON by hand.
- [ ] Have the capture record the harness commit and whether its tree is clean, the upstream commit that `build/` has checked out and whether that tree is clean, the environment versions and the exact invocation, with paths relative to the repository. The contents of `PIN` or the import path alone do not attest the checkouts.
- [ ] Run the reproduction's unit tests in the pinned environment. Commit the recorder and capture changes once they pass, so that every record can name a clean harness commit.
- [ ] Use the [remote instructions](../../../repro/upstream-soap/README.md#run-it-on-a-remote-server). Run `./run.sh --example NAME --solver open --out DIR` separately for `gemm`, `fusion` and `mttkrp`, into directories that do not yet exist in that clone: the `observed/NAME-open` the example tickets link to. Each record must report a clean harness tree and the upstream commit named in `PIN`.
- [ ] Verify `ok`, the matching binary path, all path attempts, candidate/selected groups, branch and exchange counts, received variables, responder, numerical checks where a reply exists, and reported tiles or reason for no tile. Compare to the [observed controls](../../specs/06-upstream-soap.md#findings-and-what-we-reuse), not byte-identical logs.
- [ ] Commit the verified records under the reproduction directory. State in this ticket which harness commit produced them and that the tests passed there. Link each example ticket to its command, evidence and sequential interpretation. Redirect local-preflight links before retiring that variant. Close 06 only with these checks complete and the lack of genuine MATLAB responses explicit, then push.

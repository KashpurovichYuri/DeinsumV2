# 09/06: U0 — reproduce the pinned controls

**What to build:** A fresh attested control comparison before introducing
RI cases. [Upstream protocol](../../specs/09-analysis-and-ri.md#upstream-comparison)
· [capture instructions](../../../repro/upstream-soap/README.md).

**Blocked by:** None.

**Status:** R1 done on 2026-12-26 at `18f844d`, from the harness at `e5ad976`;
open for the milestone's review. Before that, ready-for-agent (refocused on
2026-12-26).

**Refocused 2026-12-26.** This is the engine plan's capture R1, [2MM, the §II chain and RI-TK](../../plans/soap-engine.md#tickets) beside the three controls. The plan's row is its scope; the section below records what ran.

- [x] Use a clean harness checkout, clean pinned DaCe and the isolated Python 3.10 environment. Run its suite and capture GEMM, fusion and MTTKRP with the open responder in fresh destinations.
- [x] Compare versions, path, groups, direct returns, requests, replies, `Q`, tiles and effective decomposition parameters with the stored controls. Account for each delta. Preserve originals.
- [x] Link raw outputs, summaries, commands, attestation and test results. Label responder-supplied results and any failure stage. Do not treat the one-rank capture as a distributed experiment.

## R1: the captures of 2026-12-26

**Done on 2026-12-26.** The harness at `e5ad976` and the records at `18f844d`, both
on `main`. The reproduction's suite passed at each: 79 tests at the records commit,
from `repro/upstream-soap` with `conda run -n deinsum-upstream-soap python -m unittest
discover -s . -t . -p 'test_*.py'`.

**What the harness gained.** The example table takes `2mm` (`ij,jk,kl->il`), `chain`
(`ijk,ja,ka,al->il`) and `ritk` (`is,msp,inp->mn`), each on the path our declarations
expect and at unequal prime extents where that path is strictly opt_einsum's choice,
so that a wrong axis shows in the recorded expressions. Two stages follow the
analysis: `generator` runs the public entry point `deinsum.deinsum` on the string
alone, with the capture's solver in place of the one it constructs, observes the
path it takes at its own equal extents, analyzes it under the phase `generator` and
keeps the program it writes, which is never compiled or run; `generator_grids`
replays the generator's sampling on each selected group, `init_decomposition` in
memory-independent mode at `Ss = 1024` and extents 1024 for `p ∈ {1, 2, 4, 8}`, with
the local domain and what upstream printed. The stand-in pipeline gained a generator
of the same shape and one that stops before its program.

**What ran.** Each example by `./run.sh --example NAME --solver open --out
observed/NAME-open` from `repro/upstream-soap`, on one host in the
`deinsum-upstream-soap` environment: Python 3.10.22, SymPy 1.9, NumPy 1.23.5,
NetworkX 2.8.8, opt_einsum 3.4.0, SciPy 1.14.1. Every record attests the harness at
`e5ad976` and the pin at `7688e07`, both trees clean. The outputs were set aside
outside the tree between captures, so that each record would attest a clean tree,
and committed together.

**Deltas from the stored controls**, which were captured on another host at
`f1ae8da`: the host and the SciPy version (1.15.2 there); the two new stages and
their fields, `generator`, `generator_grids` and `printed`; and the generator's own
analysis, so that `solves`, `requests` and `solver_log` list the capture's analysis
and then the generator's. The analysis of the three controls is unchanged: every
path, group, `Dom_size`, `H_size`, `V`, branch, intensity, `Q`, request, reply and
tile, and the eight-word decomposition, is as stored, and `test_reference.py` maps
the package's reference onto them as before. The originals stay in the history at
`f1ae8da`.

**The new records.** The path is ours in each; the generator's own path at extent
10 is ours as well.

| Example | Extents | Selected groups | Total `Q` | Each statement's `rhoOpts` |
|---|---|---|---|---|
| 2MM | `i,j,k,l = 2,3,5,7` | `out1_1`, `out0_1`: two GEMMs, no fused candidate solved | `2*S0*S2*(S1 + S3)/sqrt(Ss)`, the sum of the two GEMM bounds | `sqrt(Ss)/2` |
| chain | `i,j,k,a,l = 5,3,2,7,11` | `out2_1`, `out1_1;out0_1`: the outer product fused into the tensor contraction, the last GEMM alone | `3*S0*S1*S2*S3/Ss**(2/3) + 2*S0*S3*S4/sqrt(Ss)` | `Ss`, `sqrt(Ss)/2`, `sqrt(Ss)/2`; the fused group `Ss**(2/3)/3` |
| RI-TK | `i,m,s,p,n = 2,3,5,7,11` | `out1_1`, `out0_1`: two groups, no fused candidate solved | `2*S0*S2*S3*(S1 + S4)/sqrt(Ss)`, the sum of the two statements' bounds | `sqrt(Ss)/2` and `sqrt(Ss)/2` |

The plan's table of questions read the pin as fusing 2MM's two GEMMs and as keeping
RI-TK apart because `H` is read through two base accesses. The records contradict
the first reading and give the second another reason; [09/09](09-dace-decisions.md#reading-of-2026-12-26-the-pins-rules-with-2mm-and-ri-tk-as-examples)
names the line: the first pruning rule stops every producer that accumulates with an
intensity that depends on `S`. For RI-TK the pin returns `sqrt(Ss)/2` for both
statements, where the plan notes the package's covers give `√S` for the second: a
difference to state when the engine's record for RI-TK is derived.

**Grids and program.** Each group's grid is computed on its own, and the sampling
equals the `pgrid` lines of each generator's program, which a test checks. 2MM,
GEMM and the chain's last GEMM: `[1,1,1]`, `[1,1,2]`, `[1,2,2]`, `[2,2,2]` at one,
two, four and eight ranks. The chain's fused group: `[1,1,1,1]`, `[1,1,1,2]`,
`[1,1,2,2]`, `[1,2,2,2]`; MTTKRP's: `[1,1,1,1]`, `[1,1,2,1]`, `[1,2,2,1]`,
`[2,2,2,1]`. RI-TK uses six of eight ranks at eight in both grids, upstream
printing `Warning!!!` and `Using 6 out of 8 processors`: `out0_1` `[1,2,3,1]` with
local domain `[1024, 512, 342, 1024]`, `out1_1` `[2,1,1,3]` with `[512, 1024,
1024, 342]`. Each program has one `Cart_create` per group; between two groups a
`Reduce`, a `Redistribute` and a `Bcast` on the intermediate; one `Allreduce` on
the output. The chain's fused group makes its product into a local array with a
`dace.map` and then a `tensordot`, with no collective between the two.

**One failure, recorded as such.** Given fusion's string alone, the generator builds
the other program, the outer product first (`j,k->jk`, then `ijk,jk->i`), analyzes
it with one exchange, `j + k;j*k`, and fails writing its driver at the pin's
`deinsum.py:336`: `ValueError: 'SiG0' is not in list`, an input whose axis symbol
is not on its group's grid. That record is complete as to its analysis, its
attestation and its sampling; its `ok` is false for that stage alone, its summary
names the stage, and a test holds it to exactly that.

**Labels.** Every reply is the open solver's, a labelled reference and not an
observation of MATLAB. The grids are `init_decomposition`'s in memory-independent
mode. The programs are text from a one-rank capture, not a distributed experiment,
and nothing in them was compiled or run. Where a fact depends on the SDFG's loops
rather than on the declaration, [09/09](09-dace-decisions.md#4-what-the-record-cannot-settle)
says so.

**Checks.** [`test_records.py`](../../../repro/upstream-soap/test_records.py)
holds all six records to the table, the grids, the generator's path and fusion's one
failure; [`test_capture.py`](../../../repro/upstream-soap/test_capture.py) runs the
stand-in pipeline, with its generator and its failing one, and the pin twice. The
records and summaries are under `observed/{gemm,fusion,mttkrp,2mm,chain,ritk}-open/`.

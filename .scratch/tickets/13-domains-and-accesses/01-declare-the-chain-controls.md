# 01: Declare the chain controls

**What to build:** Declare 2MM, 3MM, the §II chain, RI-TK and SYRK as programs beside
`gemm`, `fusion` and `mttkrp`, each on the path the reproduction's records took, so that the
solver, the statement-graph engine and the comparison with the pin have their controls and no
later ticket writes a declaration of its own.

**Spec:** [13 — Declare general statements](../../specs/13-domains-and-accesses.md)

**Blocked by:** None (can start immediately).

**Status:** ready-for-agent

- [x] `two_mm(i, j, k, l)` declares `X[i,k] = Σⱼ A[i,j]·B[j,k]` then `C[i,l] = Σₖ X[i,k]·D[k,l]`, `C` the only output; `three_mm` the chain of three such GEMMs; `chain(i, j, k, a, l)` declares the §II path `J[j,a]·K[k,a] → X[j,k,a]`, `Σⱼₖ T[i,j,k]·X[j,k,a] → Y[i,a]`, `Σₐ Y[i,a]·L[a,l] → Z[i,l]`; `ri_tk(i, m, s, p, n)` declares RI-TK as the project instructions define it, `B[i,m,p] = Σₛ C[i,s]·X[m,s,p]` then `K[m,n] = Σᵢₚ B[i,m,p]·B′[i,n,p]`, with the second operand of the second statement a distinct input; `syrk(m, n)` declares `C[i,j] = Σₖ A[i,k]·A[j,k]`. Each spells its path as the reproduction's records do (`ij,jk->ik` then `ik,kl->il`; `ja,ka->jka`, `ijk,jka->ia`, `ia,al->il`; `is,msp->imp` then `imp,inp->mn`), named in a test.
- [x] Each replays in statement order with values against a plain-loop reference at small unequal extents, and reads, writes and peak equal hand counts stated in the test. At a capacity of `total_words` the traffic is the compulsory floor plus the intermediate's store and reload; the floor is inputs plus outputs.
- [x] `analyze_io` on each returns a certified lower bound at least the floor and at most the replayed statement-order traffic at the same capacity, with the certificate naming the proof; the report groups each statement alone and each connected set, as for the published declarations.
- [x] The README names the new declarations beside `gemm`, `fusion` and `mttkrp`, and [the spec's Table 2 rows](../../specs/13-domains-and-accesses.md#the-controls-soaps-table-2) for gemm, 2mm, 3mm and syrk point at them with the term each is to reproduce.
- [x] Every existing test passes unchanged; no module command changes.

## Verification

Done on 2026-12-27. `PYTHONPATH=src python3 -m unittest discover -s tests`: 356 tests, all passing,
from 338 before; `tests/test_controls.py` adds thirteen and the docstrings of
`kernels/controls.py` five. Every existing test passes unchanged and no module command changed.
Each count has a hand derivation in a comment beside its assertion: the words resident at the
peak under the emitter's first-to-last-touch rule. Several first derivations were arithmetically
wrong; replay's resident set at the peak showed each slip, and every number was then derived
again by hand before it was kept. None is unexplained.

The replay checkbox, the second ("Each replays in statement order…"), was corrected. Its sentence
"the compulsory floor plus the intermediate's store and reload" is wrong for the default
`schedule_in_statement_order(program)`, which emits every statement as one group and retains each
intermediate. The test states both readings, each with its hand reason: with the default call at
`total_words` the traffic is the compulsory floor; with
`schedule_in_statement_order(program, release_between_statements=True)` it is the floor plus each
intermediate's store and reload, twice its size, no input being read again.

The declarations bind their extents in the order that gives every reducing statement the nest
PolyBench writes for 2MM, 3MM and SYRK, its free axes outermost and its reduction innermost, so
that statement order is the paper's program; the §II chain's product, which reduces nothing, takes
the order left over. The parameters keep the order the ticket and the records spell.

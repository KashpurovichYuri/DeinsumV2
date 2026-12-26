# 01: Declare the chain controls

**What to build:** Declare 2MM, 3MM, the §II chain, RI-TK and SYRK as programs beside
`gemm`, `fusion` and `mttkrp`, each on the path the reproduction's records took, so that the
solver, the statement-graph engine and the comparison with the pin have their controls and no
later ticket writes a declaration of its own.

**Spec:** [13 — Declare general statements](../../specs/13-domains-and-accesses.md)

**Blocked by:** None (can start immediately).

**Status:** ready-for-agent

- [ ] `two_mm(i, j, k, l)` declares `X[i,k] = Σⱼ A[i,j]·B[j,k]` then `C[i,l] = Σₖ X[i,k]·D[k,l]`, `C` the only output; `three_mm` the chain of three such GEMMs; `chain(i, j, k, a, l)` declares the §II path `J[j,a]·K[k,a] → X[j,k,a]`, `Σⱼₖ T[i,j,k]·X[j,k,a] → Y[i,a]`, `Σₐ Y[i,a]·L[a,l] → Z[i,l]`; `ri_tk(i, m, s, p, n)` declares RI-TK as the project instructions define it, `B[i,m,p] = Σₛ C[i,s]·X[m,s,p]` then `K[m,n] = Σᵢₚ B[i,m,p]·B′[i,n,p]`, with the second operand of the second statement a distinct input; `syrk(m, n)` declares `C[i,j] = Σₖ A[i,k]·A[j,k]`. Each spells its path as the reproduction's records do (`ij,jk->ik` then `ik,kl->il`; `ja,ka->jka`, `ijk,jka->ia`, `ia,al->il`; `is,msp->imp` then `imp,inp->mn`), named in a test.
- [ ] Each replays in statement order with values against a plain-loop reference at small unequal extents, and reads, writes and peak equal hand counts stated in the test. At a capacity of `total_words` the traffic is the compulsory floor plus the intermediate's store and reload; the floor is inputs plus outputs.
- [ ] `analyze_io` on each returns a certified lower bound at least the floor and at most the replayed statement-order traffic at the same capacity, with the certificate naming the proof; the report groups each statement alone and each connected set, as for the published declarations.
- [ ] The README names the new declarations beside `gemm`, `fusion` and `mttkrp`, and [the spec's Table 2 rows](../../specs/13-domains-and-accesses.md#the-controls-soaps-table-2) for gemm, 2mm, 3mm and syrk point at them with the term each is to reproduce.
- [ ] Every existing test passes unchanged; no module command changes.

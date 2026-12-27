# 01: Declare the chain controls

**What to build:** Declare 2MM, 3MM, the §II chain, RI-TK and SYRK as programs beside
`gemm`, `fusion` and `mttkrp`, each on the path the reproduction's records took, so that the
solver, the statement-graph engine and the comparison with the pin have their controls and no
later ticket writes a declaration of its own.

**Spec:** [13 — Declare general statements](../../specs/13-domains-and-accesses.md)

**Blocked by:** None (can start immediately).

**Status:** closed on 2026-12-27 at `f4e9cfc`, after a review on both axes and a confirmation
read. Implementation `d729969..83b8533`; its corrections `f4e9cfc`.

- [x] `two_mm(i, j, k, l)` declares `X[i,k] = Σⱼ A[i,j]·B[j,k]` then `C[i,l] = Σₖ X[i,k]·D[k,l]`, `C` the only output; `three_mm` the chain of three such GEMMs; `deinsum_chain(i, j, k, a, l)` declares the §II path `J[j,a]·K[k,a] → X[j,k,a]`, `Σⱼₖ T[i,j,k]·X[j,k,a] → Y[i,a]`, `Σₐ Y[i,a]·L[a,l] → Z[i,l]`; `ri_tk(i, m, s, p, n)` declares RI-TK, `B[i,m,p] = Σₛ C[i,s]·X[m,s,p]` then `K[m,n] = Σₚᵢ B[i,m,p]·B′[i,n,p]`, reduced over `p` then `i` as the benchmark contract's `K2` reduces it, with the second operand of the second statement a distinct input; `syrk(m, n)` declares `C[i,j] = Σₖ A[i,k]·A[j,k]`. 2MM, the §II chain and RI-TK spell the paths the reproduction's records chose (`ij,jk->ik` then `ik,kl->il`; `ja,ka->jka`, `ijk,jka->ia`, `ia,al->il`; `is,msp->imp` then `imp,inp->mn`; the records spell the same contractions `ka,ja->kaj → kaj,ijk->ai → al,ai->il` and `msp,is->mpi → mpi,inp->mn`); 3MM and SYRK have no record and spell their standard paths (`ij,jk->ik`, `ik,kl->il`, `il,lm->im`; `ik,jk->ij`). A test compares the three recorded controls with their records as contractions, and the other two with the standard nests.
- [x] Each replays in statement order with values against a plain-loop reference at small unequal extents, and reads, writes and peak equal hand counts stated in the test; the floor is inputs plus outputs. By default the statement-order trace retains live words across statements and moves the compulsory floor at capacity `total_words`; with `release_between_statements=True` it moves the floor plus each intermediate's store and reload.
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

The replay checkbox, the second ("Each replays in statement order…"), states what the tests
establish. Its first sentence, "the compulsory floor plus the intermediate's store and reload", held
only for the schedule released between statements: the default `schedule_in_statement_order(program)`
emits every statement as one group and retains each intermediate. The test checks both readings,
each with its hand reason: with the default call at `total_words` the traffic is the compulsory
floor; with `schedule_in_statement_order(program, release_between_statements=True)` it is the floor
plus each intermediate's store and reload, twice its size, no input being read again.

RI-TK's second reduction was declared over `"ip"`. The benchmark contract declares the same
statement with the auxiliary index outermost (`benchmarks/ri/manifest.json`'s `K2` and
`tests/test_ri_cases.py`'s `EXCHANGE` give `"reduce": "pi"`), and the project instructions keep the
auxiliary sum outermost; under the ordered contract the two are different programs. The kernel now
reduces over `"pi"`, its nest is `mnpi`, and the checkbox reads `K[m,n] = Σₚᵢ B[i,m,p]·B′[i,n,p]`.
The hand counts were derived again for the new order and none moved: both statement-order traces
touch the same words once and hold each from its first to its last touch, so reads, writes, peak
and executed updates are what they were. The retained peak is 184 at K's `(0, 10, 0, 0)`, now its
first `p` and `i`: every `B` 42, `B′[i,n<10,p]` 140 with `B′[0,10,0]` 1, and `K[0,10]`; each later
`p` of that `n` loads two `B′` and releases two `B[·,0,p]`, so it ties. The released peak is 169,
first reached at the load of `B[1,1,6]`: `B[*,1,*]` 14, every `B′` 154, and `K[1,0]`.

The declarations bind their extents in the order that gives every reducing statement the nest
PolyBench writes for 2MM, 3MM and SYRK, its free axes outermost and its reduction innermost, so
that statement order is the paper's program; the §II chain's product, which reduces nothing, takes
the order left over. The parameters keep the order the ticket and the records spell.

## Review

The range `d729969..83b8533` was reviewed on two axes, and both reviews confirmed every count,
reference and declaration by independent re-derivation. The findings, and what changed:

1. **An overclaim, in five places.** Only 2MM, the §II chain and RI-TK have records
   (`repro/upstream-soap/observed/{2mm,chain,ritk}-open/summary.md`, "path upstream chose"); 3MM and
   SYRK have none. The module docstring of `controls.py`, the README, the `path` helper's docstring
   and this ticket's first checkbox now say so. The test is
   `test_the_recorded_controls_declare_the_paths_their_records_chose`, which compares the three
   recorded controls with their records' paths as contractions, beside
   `test_three_mm_and_syrk_have_no_record_and_declare_the_standard_nests`.
2. **RI-TK's second reduction** reduces `K` over `"pi"`; see Verification for the reason and for the
   counts derived again.
3. **`build(prefix)`** in `tests/test_controls.py` has a purpose line.
4. **"Canonical order"** in `controls.py` is "statement order"; the glossary gains the term in a
   later ticket.
5. **`chain` is `deinsum_chain`** in the kernel module, the package's imports and `__all__`, the
   tests, the README and the two tickets under this milestone that name it. "What to build" above
   keeps its wording as the request it was.
6. **RI-TK is not grouped under the chain controls** in the module docstring, the test module's
   docstring or the README: it is the RI program's first variation, declared beside the controls.
7. **The first-reached peak.** Each assertion's comment names the moment `Replay.peak_at` reports
   and its resident set, where it had named a tying moment: the released traces of 2MM and 3MM
   first reach their peaks at `C`'s `(0, 6, 0)`. In 3MM's retained trace the peak of 42 is first
   reached at `C`'s `(0, 6, 0)`; `Y`'s `(0, 4, 0)` is where that statement's own maximum of 30 is
   first reached, and the comment names both.
8. **Explained figures.** Each `updates=` is stated as the prescribed work; each `groups` list and
   the loop over capacities state their reason.
9. **The references** share one `matmul` helper with a purpose line.
10. **Names.** `other` is `b_prime` in RI-TK's reference;
    `test_readme_names_every_published_declaration_in_its_section` is named for its assertion.
11. **The README's `syrk` cell** lists `m, n`, as the other cells list letters, the shape staying in
    the Statements cell.
12. **The second checkbox** states what the tests establish for each release setting.
13. **Test strength.** Run over every capacity from three to `total_words`: under the default rule
    only SYRK has a capacity where the certified bound exceeds the floor, three words, 25 against
    24, because a chain's count needs its intermediate made once and so covers no trace the rule
    permits; under the strict rule every control has one, 2MM, 3MM and RI-TK at three words (92, 92
    and 648), the chain from three to ten (541 down to 207) and SYRK at three. The chain has no
    generated order at three words, so it is taken at four (349).
    `test_a_count_above_the_floor_is_claimed_and_still_below_a_replayed_trace` asserts each bound
    above the floor with its hand derivation, a proof other than the floor named, and the bound at
    most the selected candidate's traffic at the same capacity, the fallback fitting none of them.

**Confirmation read, 2026-12-27.** `f4e9cfc` was read against both reviews by a fresh reader:
every finding above is fixed, with the first-reached peaks verified by running `peak_at` and the
counts above the floor re-derived under the strict rule; the full suite passed at 378 tests and
the three module commands printed output identical to the commit before the ticket. The one note
it left was this section's own range, re-cited above after two commit subjects were reworded
without a change of tree.

**Correction, 2026-12-27.** `ri_tk` read a distinct `B′` through the second operand of its second statement. The
benchmark contract (`benchmarks/ri/manifest.json`, `K2`, inputs `["H", "H"]`) and the RI paper read the same `B` through
both operands, `K[m,n] = Σₚᵢ B[i,m,p]·B[i,n,p]`, which the declaration's shape agreement allows only when the two AO
extents are equal: the kernel now takes one extent `m` for both AO axes, `ri_tk(i, m, s, p)`, and the `B′` of the first
checkbox and of Verification above reads `B`. The hand counts were derived again for the new nest and the double read at
`ri_tk(2, 3, 5, 7)`; the counts above were at `(2, 3, 5, 7, 11)` with `B′` a separate input, and none of them carried
over. Retained in one group: reads 115 (`C` 10 and `X` 105, each once; `B` is never stored), writes 9 (`K`), peak 76,
first reached at `B`'s `(2, 0, 6, 0)`, where `B[·,<2,·]` 28 with `B[0,2,·]` 7, every `C` 10 and `X[2,·,0..5]` with
`X[2,0,6]` 31 are resident; it stays 76 to `(2, 0, 6, 4)`, each step loading one `X` and releasing one `C`, and
`(2, 1, 0, 0)` ties with 36 `B`, `C[1,·]` 5 and `X[2,·,·]` 35. Released between statements: reads 157 (`B` 42 loaded
back), writes 51 (`B` 42 and `K` 9), peak 46, first reached at the load of `X[1,4,6]` before `B`'s `(1, 0, 6, 4)`, with
`X[1,·,·]` 35, every `C` 10 and `B[0,1,6]`; `K`'s group peaks at 43, at the load of `B[1,2,6]` before `(0, 2, 6, 1)`,
every `B` with `K[0,2]`. Under the strict rule at three words the claimed count is `B`'s, 270: its 210 updates fill 104
phases of two, 312 less 42 for creating `B`; `K`'s 126 fill 25 phases of five under its two half weights on `B`, which
sum to one, 75 less 42, under the floor. Before: reads 269, writes 33, peak 184 retained; reads 311, writes 75, peak 169
released; 648 claimed of `K`.

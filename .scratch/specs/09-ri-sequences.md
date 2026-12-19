# Report the RI contraction sequences, their thresholds and the excess below them

**Status:** drafted on 2026-12-19 and widened the same day from one sequence to six at the user's request, transformed first; its [eight tickets](../tickets/09-ri-sequences/01-declare-the-six-sequences.md) are written to the breakdown the user agreed in principle and may still be merged or split. It starts after [08 — Analyze I/O](08-analyze-io.md) closes, with its transformed tickets 01, 02, 03, 04, 06 and 08; by the user's ordering of 2026-12-20 the two raw tickets, 05 and 07, follow the distributed milestone that comes next. Every number below was measured with the package on the day of drafting or on 2026-12-20, when the Fock-matrix paragraph and its decision, the two measured orders of `TJK`, the order listed for the last exchange statement, the opt_einsum comparison and the paper's own Coulomb loop were added.

## Problem statement

`analyze_io` answers how much traffic every schedule must pay at a capacity with the larger of the compulsory floor and the capacity term. Every finite program also has a capacity from which the floor is attainable, and below it every schedule pays more.

The RI paper builds a Fock matrix by six contraction sequences: raw and transformed, for Coulomb alone, exchange alone, and both. The combined ones exist to assemble `F = h + J − K` (Eq. 5), so `J` and `K` are two accumulator sets over the same index pairs, not two unrelated outputs. Their statements fall into two kinds. Every Coulomb statement has least cover exponent one, so its capacity term exceeds the floor only at three words and the rest of its minimum traffic is a threshold question. Every exchange statement is GEMM-like, with exponent `3/2`, so its capacity term is as informative as a GEMM's. Today none of the six can be declared beside the three examples, no threshold is reported for any program, and the paper gives wall times and communication counts, not sequential transfers.

## Solution and user stories

Declare the six sequences on the paper's own paths and analyze them through the same call, transformed first. The report states each compulsory-traffic threshold when the declaration admits a proof, with a certificate and an order that attains the floor there; it bounds the excess below the threshold; and it offers the paper's blocking orders as replayed candidates. The same threshold is reported for fusion, MTTKRP and GEMM where it is known and named as unknown where it is not.

1. As a researcher with a small fast memory, I want the least capacity at which compulsory traffic is attainable, so that I can size the memory before choosing a schedule.
2. As a reader, I want the threshold to come with a certificate naming the rule, the cut and the words that must be resident there, so that I can check necessity without trusting a search.
3. As a schedule author, I want an order that attains the floor at the threshold and replays to the right numbers, so that sufficiency is measured and not asserted.
4. As a researcher below the threshold, I want a lower bound above the floor with its reason, so that I know what the missing words cost.
5. As a chemist, I want all six RI sequences declared beside the three examples, so that each is asked the same question as a GEMM.
6. As a reader of the RI paper, I want its algorithms' steps classified as GEMV-like or GEMM-like in the package's terms, so that the two kinds of I/O behaviour are predicted and not discovered.
7. As a reader of the RI paper, I want its blocking schedules replayed with actual block widths, edge blocks and final stores, so that measured traffic replaces leading estimates.
8. As a researcher choosing between the raw and the transformed route, I want their floors, capacity terms and thresholds side by side at equal extents and capacity, so that the transform's saving shows in words.
9. As a builder of the Fock matrix, I want the combined sequences treated as the program that assembles `F = h + J − K`, so that the liveness of both accumulator sets is analyzed and their shared slabs are used, and not as two unrelated outputs.
10. As a researcher comparing rules, I want to see when a threshold is proved under the strict rule only, so that permission to recompute is not silently assumed away.
11. As a reviewer, I want the tiny exact search to remain the oracle at small extents, so that a proof that disagreed with it would be caught.
12. As a researcher of the earlier examples, I want fusion's, MTTKRP's and GEMM's thresholds reported in the same shape, so that the threshold is one ingredient of every report and not a chemistry exception.
13. As a reader, I want a threshold the package cannot prove reported as unknown with its reason, so that a missing number is not read as the floor being free.
14. As a maintainer, I want each proof stated as a rule whose assumptions are checked on the declaration, so that no kernel name is recognized.
15. As a user of the command, I want one example choice that prints the six sequences, so that I can reproduce the comparison without writing a declaration.
16. As a reader comparing the declaration with the paper, I want every change of assumption listed, so that a difference in numbers is traced to its cause.

## Public interface

| Operation or result | Contract |
|---|---|
| `ri(variant, nao, naux, nocc)` | The six declarations beside the three examples, with `variant` one of `"TJ"`, `"TK"`, `"TJK"`, `"J"`, `"K"`, `"JK"`. Transformed variants take the transformed integrals; raw variants take the raw integrals, the inverse metric and its Cholesky factor. |
| `python -m deinsum ri` | One example choice printing the six comparisons, transformed first: the floor, the capacity term at each capacity, the threshold and the replayed blocking orders. |
| `report.threshold` | The least capacity in words at which the compulsory floor is attainable under a named rule, when the declaration's structure admits a proof; otherwise `None`. It names that rule, the order family that attains it, and carries a certificate of plain data: the cut and, for each word resident there, why it must be. |
| `report.lower_bound` below the threshold | At a capacity below a proved threshold, the largest of the compulsory floor, the capacity term and the proved excess, naming which is claimed. |
| `min_capacity_at_compulsory_traffic(program)` | Unchanged: the strict exact threshold of a tiny program and the oracle of these proofs. |
| `report.candidate_trace()` and `replay` | Unchanged: they count and check the RI orders as they do the other examples'. |

The seams are the existing ones, `analyze_io` with its report and `replay`, and the kernels declaration. The report gains one field; nothing else is added for a caller to learn.

## Implementation decisions

**The declarations.** Each follows the path of the paper's Algorithm 4 (Coulomb, Eq. 6 or 9) or Algorithm 5 (exchange, Eq. 7 or 10), with the transformed variant obtained by removing the metric steps as the paper describes. Write `M=N_AO²` and `P=N_aux`. AO indices are `i, j, r` for the paper's µ, ν, σ; auxiliary indices `b, c, p` for `B, C, P`; the occupied orbital `o` for the paper's `i`. `D` is the density, `C` the orbital coefficients, `F` the transformed integrals, `E` the raw ones, `X` the inverse metric and `L` its Cholesky factor.

| Variant | Statements, in order | Inputs | Output | Compulsory floor |
|---|---|---|---|---|
| `TJ` (Eq. 9) | `V[p] = Σᵢⱼ F[p,i,j] D[i,j]`; `J[i,j] = Σₚ F[p,i,j] V[p]` | `F, D` | `J` | `PM+2M` |
| `TK` (Eq. 10) | `T[p,o,i] = Σᵣ C[o,r] F[p,r,i]`; `K[i,j] = Σₚₒ T[p,o,i] T[p,o,j]` | `C, F` | `K` | `N_occ·N_AO+PM+M` |
| `TJK` (Eqs. 9, 10) | those of `TJ`, then those of `TK` | `F, D, C` | `J, K` | `PM+2M+N_occ·N_AO` |
| `J` (Eq. 6) | `V[b] = Σᵢⱼ E[b,i,j] D[i,j]`; `W[c] = Σ_b X[c,b] V[b]`; `J[i,j] = Σ_c E[c,i,j] W[c]` | `E, D, X` | `J` | `PM+2M+P²` |
| `K` (Eq. 7) | `T[i,o,b] = Σᵣ C[o,r] E[b,r,i]`; `G[i,o,p] = Σ_b T[i,o,b] L[b,p]`; `K[i,j] = Σₚₒ G[i,o,p] G[j,o,p]` | `C, E, L` | `K` | `N_occ·N_AO+PM+P²+M` |
| `JK` (Eqs. 6, 7) | those of `J`, then those of `K` | `E, D, X, C, L` | `J, K` | `PM+2M+2P²+N_occ·N_AO` |

**Changes of assumption against the paper.** The model is dense: no permutational symmetry and no triangular storage, so every statement runs over its full domain. The factor ½ of Eqs. 7 and 10 is a scalar and is omitted. The paper transposes the exchange intermediate after its first contraction in the raw sequence (Algorithm 5, line 5; the transformed sequence removes lines 5 and 6 and applies `SYRK` to the intermediate as written); an access must match its tensor's shape, so the declaration has the raw first statement write the intermediate in the transposed layout from the start. Each statement reduces in the order the table lists its sums. The table reverses the paper in one place: Eqs. 7 and 10 list the occupied sum before the auxiliary one, and the last exchange statement of each exchange sequence instead reduces with `p` outermost, the order the slab-interleaved schedule below needs and a choice the paper's `SYRK` leaves open, since it fixes no scalar order. A raw sequence and its transformed counterpart then differ only by the metric steps. The paper builds `J` and `K` by separate algorithms, 4 and 5, each ending in its own reduction, and states no combined loop; the combined sequences pair them as its `RI-JK` and `RI-TJK` do. `X` and `L` are supplied, not computed.

**The Fock matrix.** The combined sequences exist to build `F = h + J − K` (Eq. 5). Their compulsory traffic is the same whether the outputs are `J` and `K` or the single Fock matrix with the core Hamiltonian as an input: `2M` words either way, the reads of `h` replacing the writes of the second accumulator set. So the two-output declarations are exact proxies for the Fock build's floor, and they misstate only its fast memory, in three ways. Where both accumulator sets are resident, as in the interleaved order below, assembling the Fock matrix from two resident accumulators adds one word, the element of `h`, and no transfer. Where one set is complete and stored before the other exists, as in the separated order, that set must be kept resident through the second build, `M` words more at the peak, or read again, `M` more transfers. One accumulator fed by both builds would instead save `M` words wherever both sets are live: by the measured composition of the interleaved order's peak, that peak would be `3M+(2N_occ−1)N_AO+1`. For any one order the proxy needs at most `M` words more than the Fock build and never fewer, so its threshold exceeds the Fock build's by at most `M`. The declaration language cannot say a shared accumulator today: a statement is `output += left * right`, each tensor has one producing statement, and there are no coefficients. It needs two writers, a sign and a stated arithmetic, because interleaving the two ordered chains keeps each reduction's order but changes the rounding of the combined sum. **Decision of 2026-12-20:** keep the proxy and report these costs with each combined sequence. The shared accumulator belongs to the distributed milestone's spec, where its saving is in communication: the paper reduces `J` and `K` in two all-reduces (Algorithms 4 and 5, their last lines), and one accumulator would need one.

**opt_einsum.** Its optimal path on each equation written as one expression is the paper's for `TJ`, `TK` and `J`. For `K` it contracts the two Cholesky factors into the metric first, where the paper contracts each intermediate with its factor, and its greedy path differs for `J` and `K` as well. It does not choose the order inside one contraction: it hands the pair to `tensordot`, whose result matched neither scalar order bitwise, while NumPy's own `einsum` loops on the `[p,o,i]` layout rounded exactly like the auxiliary-outermost order on the machine of the check. That order therefore stays a declared choice, consistent with the layout. Measured with opt_einsum 3.4.0 and NumPy 1.23.5 at `N_AO=9`, `N_aux=7`, `N_occ=3`; the package depends on neither.

**One slab for both builds.** In `TJK` the slab `F[p,:,:]` is read by `V[p]`, by the `J` updates at `p` and by the `T` rows at `p`. Two structured orders attain the floor under the strict rule at every size tried, a grid with `N_AO` from 2 to 8, `P` from 2 to 8 and `N_occ` from 1 to the smaller of `N_AO` and 4, and the six points that follow. An order that interleaves the builds slab by slab peaks at the exchange stage of a middle slab, where `D`, the `F` slab, both accumulator sets, the orbital coefficients and all of a `T` slab but one row are resident: `4M+(2N_occ−1)N_AO+1` words for `P≥3`, independent of `P`; with two slabs its peak is lower and no closed form is claimed. The same statements run one build after the other keep every slab of `F` resident from its Coulomb stage to its exchange stage and peak at `PM+max(M+2,(2N_occ−1)N_AO+1)`: in the Coulomb stage while `N_AO≥2N_occ−1`, in the exchange stage while `N_AO≤2N_occ−2`. The interleaved order is the smaller from `P=4` while `N_AO≥2N_occ−1` and from `P=5` while `N_AO≤2N_occ−2`, where the two tie at `P=4`; the separated order is the smaller at `P=3`. Measured at `(N_AO,P,N_occ)` of `(2,2,1)`, `(4,3,2)`, `(4,8,2)`, `(8,8,2)`, `(8,16,2)` and `(16,8,4)`: 16, 77, 77, 281, 281 and 1,137 words interleaved, against 14, 66, 146, 578, 1,090 and 2,306 separated. The interleaved order needs the last exchange statement declared with `p` outermost. Declared with `o` outermost, the same order is refused as out of order once `N_occ≥2`; with one occupied orbital the two orders coincide. Neither peak is a threshold: at `2, 2, 1` the tiny search attains the floor in 11 words where the separated order needs 14.

The raw combined sequence has no order independent of `P` at compulsory traffic. Its first update of `J` reads a complete `W[c]`, which needs every `V[b]` complete and so every integral read, and every slab still has its `J` use pending; so all `PM` integral words are resident together. The slab-shared order tried attains the floor and peaks at 720 words at `(8,8,2)`, 512 of them integrals, and at 1,568 at `(8,16,2)`, 1,024 of them integrals.

**Exponents.** Every Coulomb statement has least cover exponent one: the three-index tensor touches every axis. Every exchange statement has exponent `3/2`, each axis lying in exactly two of its three accesses. The last exchange statement reads one tensor twice, so its half weights are summed by tensor to `(1, 1/2)`, the cap of the matrix square.

**The regimes, measured at `N_AO=N_aux=8, N_occ=2`.** Capacity terms are the half-weight cover's, each statement counted alone against its program's floor.

| Variant | Floor | Exponent 1 / `3/2` statements | Capacity term above the floor, in words |
|---|---|---|---|
| `TJ` | 640 | `V, J` / none | at 3 only: 757 |
| `TK` | 592 | none / `T, K` | `T` at 3, 4 and 8: 1,405; 895; 620. `K` at 3 only: 635 |
| `TJK` | 720 | `V, J` / `T, K` | `V, J` at 3 only: 757. `T` at 3 and 4: 1,405; 895. `K` never |
| `J` | 704 | `V, W, J` / none | `V, J` at 3 only: 757. `W` never |
| `K` | 656 | none / `T, G, K` | `T` at 3 and 4: 1,405; 895. `G` at 3 and 4: 1,277; 767. `K` never |
| `JK` | 848 | `V, W, J` / `T, G, K` | Coulomb statements never. `T` at 3 and 4: 1,405; 895. `G` at 3 only: 1,277. `K` never |

**Tiny strict thresholds, by the exact search.** Threshold in words, floor in parentheses. Every point has one occupied orbital, where the two reduction orders of the last exchange statement coincide.

| `N_AO, N_aux, N_occ` | `TJ` | `TK` | `J` | `K` |
|---|---|---|---|---|
| `2, 2, 1` | 10 (16) | 6 (14) | 12 (20) | 8 (18) |
| `2, 3, 1` | 13 (20) | 8 (18) | 17 (29) | 11 (27) |
| `2, 4, 1` | 13 (24) | 9 (22) | 22 (40) | 13 (38) |
| `3, 2, 1` | 20 (36) | 8 (30) | 22 (40) | 11 (34) |

At `2, 2, 1` the combined sequences need 11 words for `TJK` (floor 22) and 12 for `JK` (floor 30).

**Prove necessity by a cut.** For any trace of compulsory traffic there is a moment at which named words are resident together: a live accumulator that is not yet final, a once-read input with a remaining use, the operands of the pending update. The certificate states the moment and each word's reason as plain data, and the package checks the reasons against the declaration. Claims to prove or correct: `TJ` needs `2M+2` when `P=2` and `3M+1` when `P≥3`; `J` fits `PM+P+2` at its four points, the metric step forcing every `V` complete before any `W`, so the integrals stay resident until the last update of `J`; the others are open.

**Prove sufficiency by an order that replays.** For `TJ` the p-slab order is one emitter group: for each `p`, finish `V[p]` from all `(i,j)`, then update every `J[i,j]` at that `p`. It attains the floor with the right numbers and peaks at `3M+1` for `P≥3` (13, 28, 49 and 193 words at `(N_AO,P)` of `(2,3)`, `(3,3)`, `(4,5)` and `(8,8)`) and at `2M+2` for `P=2` (10 words at `(2,2)`); one word fewer refuses the trace. A first slab holds `D`, the `F` slab, `V[0]` and the first `J` accumulator; a middle slab holds `D`, the `J` accumulators, the `F` slab and one `V` word; in the last slab each `D` word is released as it is used. The paper's own loop, Algorithm 4, is its control: two passes over the AO index with every auxiliary together. Run with the integrals resident it also attains the floor and peaks at `PM+P+1` (521 words at `N_AO=P=8`); run in two passes it streams in `P+2` words and reads the integrals twice, `2PM+2M` transfers plus `2P` when `V` is spilled between the passes: 38, 134, 304 and 1,168 at `(N_AO,P)` of `(2,3)`, `(4,3)`, `(4,8)` and `(8,8)`, against floors of 20, 80, 160 and 640. For the other sequences the paper's loop structures are the orders to replay.

**Name the rule.** The tiny search and these proofs are strict. `V[p]` and the exchange intermediate have many readers, so permission to recompute may lower a threshold. The report states a strict threshold as such, and a threshold under permission only when it is proved.

**Bound the excess below the threshold by residence.** Compulsory traffic needs certain words together; a schedule that cannot hold them pays for what it drops. Each such statement is data of the same certificate shape, checked on the declaration, and adds to the lower bound only where it is proved.

**Offer the blocking orders as candidates.** Both are counted by the same value-free replay at equal capacities with actual widths, edge blocks and final stores. The leading estimates of the plan for `TJ`, `5PM` and `(2+3/S)PM`, are compared with the measured costs and not adopted.

**Report the earlier examples in the same shape.** Fusion's six words come from note 4 with its premise checked on the declaration. MTTKRP's eleven at `2⁴` is by exhaustion, so its necessity is named as unproved. GEMM has the tiny exact threshold only.

**Keep the seams.** A proof or an order deepens the module that owns it: thresholds beside the phase bounds, the declarations and their orders in the kernels module. The report selects among what they return and proves nothing itself. The project instructions name three example choices, three declarations, RI-TJ as the first chemistry target and RI-K as deferred; this milestone changes those four lines when its first ticket lands, each with the user's agreement, and the line on the solver seam changes when [08/02](../tickets/08-analyze-io/02-projections-and-tile.md) closes.

## Testing decisions

- A good test crosses the public interface only: `analyze_io`, `report.threshold`, `candidate()` with `candidate_trace()`, `replay`, and the tiny search as oracle. The proof helpers get no tests of their own, and each test is named for one claim with its inputs and expected result.
- Prior art: `tests/test_analyze.py` for the report interaction, `tests/test_exact.py` for the tiny oracle, `tests/test_mttkrp.py` for a kernel's families and witnesses, and `tests/test_cli.py` and `tests/test_readme.py` for the command and the README blocks.
- Controls: the two tables above, the floors, the interleaved and separated peaks of `TJK`, the traffic and peak of the paper's Coulomb loop, and the replayed thresholds of fusion (14 transfers at six words) and MTTKRP at `2⁴` (21 transfers at ten words and 20 at eleven).
- An exact least traffic at an arbitrary capacity is out of scope, so an excess bound is checked where a replayed schedule attains it, and by the thresholds at both ends.
- A declaration whose extents make two axes equal can hide a wrong access layout: the scratch run passed at `N_AO=N_aux=2` and failed at `P=3`. Declare with unequal extents in at least one test of each sequence.

## Out of scope

The transform itself (Eq. 8, Algorithm 3) as a program of its own, which follows as a separate spec. Permutational symmetry and triangular domains, sparse integrals, distributed execution, reassociation and split reductions. The paper's wall times, which measure its implementation and not transfers in the dense sequential model. The joint MTTKRP budget, an independent line of the [plan](../plans/deinsum-plan-2026-12-14-recomputation-then-analyze-io.md#8-after-the-baseline-analysis).

## Further notes

The [plan](../plans/deinsum-plan-2026-12-14-recomputation-then-analyze-io.md#8-after-the-baseline-analysis) holds the regime table this milestone completes and the stages that follow. [08/03](../tickets/08-analyze-io/03-statement-groups.md) already takes the `TJ` program as its unfamiliar control and reports its floor; this milestone adds the threshold, the excess and the other five sequences. The declarations were first written as a scratch script of the drafting session; the tests repeat its measurements.

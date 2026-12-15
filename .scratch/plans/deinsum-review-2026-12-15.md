# Review of the December 14 Deinsum plan — decisions and proposed tickets

The [agreed plan](deinsum-plan-2026-12-14-recomputation-then-analyze-io.md) remains the source for decisions already taken. This is a review draft for milestones 06–08, not a new execution rule or an approved ticket queue.

**Recommendation:** keep recomputation before `analyze_io`. First establish what a legal trace is; then establish what is true of *all* such traces; only then automate producing candidates. Keep `Program`, `Point`, `Move`, independent numerical replay, and the strict tiny search. The change with the greatest leverage is specifying which saved value version a repeated update can use.

## 06 — What the remote runs settle

Use the three `repro/upstream-soap/observed/{gemm,fusion,mttkrp}-open/` directories from `host01`. The `local-gemm-open` capture is a separate preflight.

| Record | Observed | What to reuse or reject |
|---|---|---|
| GEMM | Two identical optimization exchanges, `i*j+i*k+j*k;i*j*k`; one group selected. With the open reply DaCe reports `2IJK/√S`. | Reuse the three projections. The reduction edge accounts for `ij`; it does not mean a read of a zero accumulator. Compare 368 at `X=24` and 374 at `X=19` against a 576-transfer replay, all at `S=8`, size eight. |
| Fusion | Equal sample extents first chose the outer product; `(I,J,K)=(4,4,64)` produced the fixed path. Five solve calls, zero optimization exchanges: direct returns for `h`, `y`, and the fused group. Upstream selected separate groups costing `IJK+IJ` in total; the evaluated fused group cost `IJK`. | Inspect all candidates and the selection. The upstream decision compares groups at the current node, not totals of complete partitions. A finite counterexample to importing selected `Q`: at size eight and `S=19`, immediate consumption costs 528 reads + 8 writes = 536, below 576. |
| Fixed-path MTTKRP | Four exchanges for three distinct requests; the consumer-alone request occurs twice. The selected fused request contains `i*l`. At eight words DaCe's reported inner tile is `(2, streaming j, 2, 2)`; its one-process local domain is `8⁴`. | Fig. 4 prints an input-only constraint without `IL`. Retain the actual request. Neither selected group nor tile measures how often `x` was recomputed or certifies a legal sequential reduction. |

These are real DaCe analysis runs with a local open responder. Fusion's direct branches are observed upstream behaviour; no MATLAB response has been observed. SOAP 2021, proof of Lemma 5, permits vertex recomputation. Deinsum §IV-E describes immediate reuse and a parallel decomposition; neither source establishes our in-place word semantics, output-once restriction, or a sequential traffic improvement.

## 07 — Acceptance contract: the same declaration under two rules

**User story.** A schedule author keeps the arithmetic path, inputs, outputs, reduction order and capacity fixed, changes which intermediates may be recomputed, and can compare correct outputs, physical traffic, peak and executed updates.

**Replay.** Separate (a) the value version held in each memory slot, (b) whether an update has ever executed, and (c) how many updates executed in total. Version `r` means exactly `r` reduction steps have completed. Zero-based step `k>0` needs resident version `k` and writes `k+1`. A consumer needs the resident *completed* value, not just historical completion. Final outputs must hold that version in slow memory. Require every prescribed chain to complete at least once, including a declared statement with no consumer. Two stores to one word overwrite one slow slot; this is addressed in-place pebbling, not unrestricted storage of scalar-DAG vertices.

**Recommended decision:** retain the agreed `True` default for intermediates and strict legacy behaviour under `False`. Treat a mapping as an allowlist (`{} == False`); reject invalid keys, outputs and non-Boolean values. For permitted words let a saved prefix supply a repeated suffix; for protected words reject *any* already-executed point. In the relaxed case replay need not search for a future way to recover a discarded value: require the actual trace to supply valid operands and finish. Keep legacy strict-mode rejection cases. Apply the same normalized rule in candidate selection and expose it with the result.

| Decisive public test | Expected behaviour |
|---|---|
| Two-step `h`: `H0; store h; H1; drop h; load h; H1` | The last update repeats a nonzero step; accept the suffix only if `h` allows recomputation and the saved prefix survived. Reject for an output. |
| `H0; H1; store h; H0; consume h` | Reject the partial resident value despite the completed slow copy. Dropping the partial then loading the completed copy supplies the consumer in the checkpoint model. |
| `x=a*b; y=x*c; dead=d*e`; execute `x,x,y` | Reject incomplete declared work despite the correct `y` and an executed count equal to `program.work`. A repeated use of a protected value also cannot discharge another consumer's use. |
| `x=a*a; u=x*a; t=u*a; y=x*t`; only `x` recomputable, `a=2` | `load a; x; u; drop x; t; drop u; x; drop a; y; store y`: output 64, one read, one write, peak three, five updates. The strict compulsory threshold is four. This is why the mode on an exact result matters. |

**Hand schedules.** A group split is a release decision. A split between a definition of `x` and a later read may require a store; a fresh definition in the next group does not. Do not flush merely because control switched from a producer to a consumer inside a fused group. Test both outcomes. The generator and replay may share the declaration and rule; replay must not trust the generator's memory accounting.

The fixed MTTKRP consumer reduces lexicographically in `(j,k)` with `k` faster. At `J=K=2`, taking a width-one `k` block and streaming all `j` visits steps `0,2,1,3`. Reject it. Require an alternative order to pass replay with `J>1` and a proper `k` subtile, or document why that tile needs a different arithmetic model. Report traffic, peak and extra work at matching capacities; record failures to fit instead of comparing their costs. In fusion each `h` has only one consumer. Repeating `h` need not reload `T` if the operands are still resident. Count what the trace does.

### Proof and reference are different deliverables

1. **Finite box problem.** A fractional cover bounds box work. It need not attain the maximum for a finite budget. Example: maximize `ij` subject to `ij+i+j ≤ 8`, `i,j ≥ 1`. The true maximum is 4 at `(2,2)`; the minimum-weight cover `(1,0,0)` gives the cap 8. KKT at fixed budget need not produce a minimum-weight cover. State equality conditions, positive terms left at zero weight, and length constraints. Label fusion's `ρ=1` a direct leading-degree return, not a solved finite tile. Treat numerical checks as corroboration.
2. **Arbitrary phases.** Use the fractional projection inequality for arbitrary sets of consumer points (not just boxes). First prove which distinct addresses a phase pays for. State the producer conditions: completing a multi-step intermediate in a phase does not imply its earlier operands occurred there. For 07 the four-projection argument covers the fixed one-step product of external factors feeding once-only output updates. For general declarations check corresponding structural hypotheses or use a weaker bound.
3. **Finite charge conversion.** Specify the cuts, artificial marks, conversion to physical reads + writes, final short phase and compulsory floor. Use integer powers/comparisons, not floating floors. Maximize over integer `X>S` with a justified stopping criterion; for these monotone work caps the phase term stops improving once one phase can cover all required work. In general clear denominators of the individual rational weights and coefficients, not merely the denominator of their sum.

| At size eight, `S=8` | Best `X` | Lower bound in words | Quantifier |
|---|---:|---:|---|
| GEMM | 19 | 374 | Every schedule |
| MTTKRP, compute `x` once | 22 | 2,498 | Every trace satisfying compute-once for `x`; subtract the 512 artificial production marks |
| MTTKRP, local or incoming `x` | 19 | 1,551 | Every trace under the permissive rule |
| MTTKRP, only phase-local `x` | 19 | 3,212 | Only when every counted consumer's `x` was made in its **counting phase for this `X`** |

At `X=20`, `floor(f)=16` and `floor(g)=17`; the mixed and compute-once bounds are 1,488 and 2,368. Retain both at the same `X`. The historical tiny 21/20-transfer MTTKRP conclusions at 10/11 words concern the strict rule; the traces remain attainable under permission to recompute. To claim the six-word fusion threshold remains necessary under recomputation, give the pruning argument: at compulsory traffic no `h` is spilled; keep only the pass feeding each `h`'s sole consumer. The strict witness alone proves sufficiency.

**A direct test of the 3,212 premise.** With eight rows and one `j,k,l`, keep `v,w` resident. In each row load `t`, make `x`, immediately update fresh `u`, store `u`, release `u,t`. Use `S=8`, `X=19`: the load of `t` for zero-based row four is mark 11; its first `u` update is mark 12 and starts the next phase. Producer and consumer are adjacent in a single box, yet this `x` is incoming. Thus a generator name, and even adjacency, cannot justify this bound. Check phase membership for the stated budget or leave the number explicitly conditional.

**Optional, cheap work/traffic comparison:** in fixed MTTKRP let `R` be extra one-step product evaluations. Mark all `P+R` creations. The three-projection argument at `X=22` gives `Q ≥ 2498−R`. This is a trace-conditional statement, not an unconditional replacement for 1,551. No cost model is needed. The ratio of the two proposed leading expressions with coefficients 2 and 3 is `(2/3) S^(1/6)`; their ratio is not a measured speedup. Keep the compulsory term and size regime in scaling claims.

## 08 — Acceptance contract: automatic analysis

**User story.** From a supported dense ordered declaration, capacity in scalar words and rule, obtain a symbolic whole-program bound, its justification and any applicable continuous reference. Request a candidate separately, then replay it with numerical inputs. No caller-supplied graph, proof, strategy-specific bound or kernel name is needed to get the default report.

- Build the SDG and supported candidate groups from the declared accesses. Describe the inspected groups, treatment of aliases, projections charged, and reason for selection or fallback. Combine unconditional bounds by maximum. Do not sum group costs without proving disjoint charges or select the strongest member of incompatible conditional bounds.
- Make the proof record plain data: scope (program, rule, capacity, counted updates and extra hypotheses), distinct-address premises, projection weights, mark definitions/corrections, `X`, exact floors, end-phase arithmetic and compulsory floor. Identify the group/source for an optional continuous reference; lack of an attained reference tile is a valid result. Lean is not an acceptance requirement.
- Make symbolic construction independent of numerical inputs and scalar enumeration. Only on candidate request, try a documented finite deterministic family (fallback, immediate consumption, legal clipped boxes, rematerialization where supported). Define the integer neighbourhood, axis traversal, clipping and ties so results are reproducible. Minimize physical traffic, then peak, then stable family order. Candidate evaluation can use value-independent trace validation; numeric replay still checks outputs and costs without trusting the order or the proof. Repeated requests yield fresh traces. Preserve rule and capacity end to end.
- Distinguish a candidate, no fitting member of this family, and a proof that a required update's distinct words cannot coexist. An ordering that needs four slots when another needs three is not such a proof. Likewise “may recompute” does not guarantee a fitting or beneficial recompute candidate. Return the compulsory bound and reasoning when stronger premises fail.

## Tickets for agreement

| Slice | Blocked by | Deliverable and exit check |
|---|---|---|
| 06 close: trustworthy records | Existing captures | Fix post-solve `variables`; compare to decoded replies for successful exchanges, retain empty direct-return cases. Recapture all three from the fixed harness on the server into fresh directories; record both actual Git revisions, source status, environment, commands, JSON, log and summary. `PIN` and an import path alone do not prove a clean checkout. Publish the verified replacements and ticket interpretations together before retiring local-preflight links. No MATLAB gate. |
| 07/01: replay a saved or recomputed value | Agreed execution semantics | Normalize policy; separate history from resident versions; check full coverage and final stores; count updates. Exercise the four tiny examples above, the strict rejection suite and mixed-policy fan-out. Document default compatibility. |
| 07/02: hand witnesses under both rules | 07/01 | Produce same-capacity, numerically checked tables for fusion and fixed MTTKRP (`2⁴`, `8⁴`), including protected, recomputed and no-fit cases. Check ordered/clipped loops and distinguish stores from redefinitions. |
| 07/03: rule-qualified bounds and note 4 | Settled 07/01 execution contract; 07/02 for final witness comparisons | Derive the box and arbitrary-phase results separately; check finite budgets and tables; include a mixed-supply trace split by a cut and a nonattaining cover. Publish certificate premises, not only integers. |
| 07 review / 08 renumber | 07/01–03 | Review the milestone's commit range, update terminology, examples and historical no-recompute qualifications; move old 07 specs/tickets to 08 and repair links. Migrate still-useful handoff evidence before retirement. |
| 08/01: report + on-demand fallback | 06 closure and 07 review | Weighted sum at `S=5`: score 15, peak ≤5, `12 ≤ lower_bound ≤ traffic`; huge symbolic-only query, fresh traces, mixed policy and the three candidate outcomes. |
| 08/02: single-statement proof + tile | 08/01 | GEMM 374 at `X=19`; compare the finite family with the 576-transfer control. Test renamed axes/tensors, transposed or overlapping accesses, clipped edge, exponent one, and no attained tile. |
| 08/03: groups + immediate consumption | 08/01, 08/02 for reuse of cover results | Analyze fusion and the weighted sum without kernel dispatch; justify the whole-program bound, explain intermediate residency, replay a candidate against the six-word witness. |
| 08/04: shared products | 08/02–03 and 07/02–03 | Recover the applicable MTTKRP proofs from structure; select a legal finite-family candidate under each supported policy; verify mixed-policy, unequal-extent and phase-cut cases, plus the same-`X` and strict tiny controls. |

**Deferred:** exhaustive search with recomputation; arbitrary intra-group eviction; a joint optimized budget for incoming/local consumers; a combined compute/traffic objective; proof-assistant checking; reassociation; path selection; distributed execution. Dense RI-TJ is the next chemistry target, not a test disguised as a prerequisite for 07.

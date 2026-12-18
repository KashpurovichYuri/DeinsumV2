# Replay and bound a fixed contraction with selective recomputation

**Status:** [01 — Replay value versions](../tickets/07-recomputation/01-replay-value-versions.md), [02 — Compare hand schedules](../tickets/07-recomputation/02-hand-schedules.md) and [03 — Prove rule-qualified bounds](../tickets/07-recomputation/03-phase-proofs.md) were completed and reviewed on 2026-12-17. The pre-08 review at `3d0c178` found two invalid applications of the product proof and two replay regressions. Start with [04 — Check the product projections](../tickets/07-recomputation/04-product-projections.md); [05 — Count prescribed operand uses](../tickets/07-recomputation/05-operand-uses.md) and [06 — Snapshot the execution rule](../tickets/07-recomputation/06-rule-snapshot.md) are independent corrections. [Milestone 06](../tickets/06-upstream-soap/04-close-remote-evidence.md) remains closed.

## Problem and user stories

Today a scalar update can run only once. Deinsum §IV-E, Fig. 4 motivates producing a shared product close to its consumers. To test that idea, vary **permission to repeat work**, keeping the declaration, arithmetic, input data, final outputs and fast capacity fixed.

1. As a schedule author, I can allow repeats for one intermediate while protecting another, without copying or editing the `Program`.
2. As a reader of a trace, I can tell which value version a load restores, whether a repeated update is legal, and how much extra work the trace executes for its measured traffic.
3. As a researcher, I can compare a DaCe-inspired schedule with existing witnesses under the same ordered reduction. A failed fit or a slower schedule is an informative result.
4. As a reader of a lower bound, I can distinguish a statement about every execution under the rule from one about a narrower class of consumers in a counting phase.

## Execution rule

`replay(program, inputs, capacity, trace, recomputation=True)` keeps the existing `Point` and `Move` interface. `recomputation` is a keyword identifying **permission**, not an instruction to recompute. Validate against the declaration before consuming the trace.

| Supplied rule | Recomputable tensors |
|---|---|
| `True` (new default) | All produced tensors except declared final outputs |
| `False` | None; preserve today's trace acceptance and rejection |
| A mapping of intermediate name to `bool` | Exactly the keys explicitly set to `True`; omitted and `False` entries are protected |

For eligible intermediates `x,h`, `{"x": True}` and `{"x": True, "h": False}` mean the same thing; `{}` means `False`. Reject unknown names, inputs and final outputs **even when mapped to `False`**. Reject non-Boolean values, including `0` and `1`; reject unsupported rule forms. An output that is also read by a later statement is still protected.

Resolve these spellings once into an immutable, program-relative permission set. Replay, the proof and the move generator consult the same decision for a tensor; none reinterprets missing keys. Keep the **rule**, a **strategy's** choice of orders, and a **proof's extra hypotheses** separate. A **strategy** is a named family of candidate orders together with the hypotheses of any conditional bound; `reuse` and `recompute` are the two. `False` is the **strict** rule and `True` the **default** rule. This leaves room to add another execution rule at this seam without putting a strategy or a solver on `Program`.

### Versions, coverage and traffic

- Each address has at most one fast slot and one slow slot. For a produced word, version `r` means `r` ordered reduction steps have completed. A point at zero-based step 0 starts from a free zero. A point at step `k>0` needs resident version `k` and writes `k+1`. Both operands and the distinct accumulator must fit during the update. A produced operand must be resident **and complete**.
- A store copies the resident value and version into its slow slot, replacing the previous checkpoint. A load restores the saved version into a free fast slot. For a permitted word, a later fast update need not discard its slow checkpoint: restart at step 0 or reload a saved prefix and repeat its suffix. For a protected word, no prescribed point may repeat, including a nonzero step after a reload; a stale partial cannot stand in for its current value or final store.
- Distinguish resident versions, historical completion of prescribed chains, and total executed updates. On completion every declared chain, including one with no consumer, must have reached its final version at least once. Every final output word must have that version in slow memory. Repeated work cannot compensate for omitted work.
- Under the strict rule keep rejection of dropping an unsaved live word. Under a rule that permits it, a value may be discarded without a spill. Permission does not guarantee its inputs can be recovered; check the **actual subsequent trace** and final coverage instead of searching for a possible continuation at every drop. A second use by the same repeated consumer does not discharge another consumer's dependency on a protected value.
- `Replay.updates` counts executed points, while `program.work` counts prescribed points. Reads, writes and peak remain in scalar words. Tiny exact searches and their order counts still describe `False`; their traces are also permitted under `True`, but necessity does not transfer with a witness.
- Legality and counting have one implementation inside `replay`. [08](08-analyze-io.md#public-interface) measures candidates by running that engine without numerical values; no second checker is added beside it.

SOAP (2021), proof of Lemma 5, permits vertex recomputation. Our ordered, in-place, output-once model is an explicit choice: a slow slot does not keep every historical DAG vertex.

## Schedules and proofs to compare

Use the [remote MTTKRP analysis](../tickets/06-upstream-soap/03-mttkrp.md) as the starting point. Its fused request includes `i*l`. The open solver's continuous box, DaCe's reported inner tile `(2, streaming j, 2, 2)` at `S=8`, and a concrete clipped order are different objects. Each output reduces in lexicographic `(j,k)` order with `k` faster. A generator group may contain both statements; release at a group split based on whether the **value** is read again or freshly defined. A group is not a proof phase.

For fixed-path MTTKRP, `P` counts one-step products of external factors and `W` counts once-only consumer updates. In [note 3](../../papers/notes/mttkrp.tex), cut before the next mark once `X−S` marks have accrued. Mark loads and first output creations (covered by final stores). For the compute-once proof also mark each product creation and subtract `P` artificial charges. For general interleavings a consumer's product is **local** (made in the consumer's counting phase) or **incoming** (made in an earlier phase). At all extents eight, `S=8`, the controls for these particular proofs are:

| Consumer supply | Exact updates cap per phase | Best integer `X` | Lower bound on total transfers |
|---|---|---:|---:|
| Each `x` computed once | `floor(g)` | 22 | 2,498, valid under the compute-once hypothesis |
| Mixed local and incoming `x` | `floor(f) + floor(g)` | 19 | 1,551, valid for every permitted trace |
| Every consumed `x` made in its counting phase at this `X` | `floor(f)` | 19 | 3,212, **conditional** |

Here `g²=X³/27` and `f³=4X⁵/3125`. Use `max(Q₀, (X−S)(ceil(W/cap)−1) − artificial_charges)` with the charges of the chosen proof. At `X=20` the floors are 16 (`f`) and 17 (`g`): compare 1,488 with 2,368 **before** changing the budget. A strategy label cannot certify 3,212. Even adjacent producer and consumer updates in one box may straddle a phase cut.

### Product projections across statements

The following gives sufficient premises for applying the two counts using `f` to another declaration. Note 4, Part B proves them for the named MTTKRP path; [07/04](../tickets/07-recomputation/04-product-projections.md) brings the public checks into agreement with this argument.

1. **Find the actual factors.** The consumer writes a required final output `U`, reads one produced operand `x` and one external operand `T`. The maker of `x` has no reduction and reads two external operands `F,G`. If it writes `x[p₁,…,pᵣ]` and the consumer reads `x[c₁,…,cᵣ]`, a read at consumer point `z` selects the unique maker point with `pₕ = z[cₕ]` for each dimension `h`. In each maker factor access replace each label `pₕ` by `cₕ`, preserving tensor identity and dimension order. Call the resulting accesses `F′,G′`. This also works for a scalar (empty correspondence) and for `x` in either operand position.
2. **Check coverage on the accesses.** In consumer coordinates, `T,F′,G′,U` must cover every consumer axis with weights `(2/3,1/3,1/3,1/3)`; `T,x,U` must do so with `(1/2,1/2,1/2)`. Check each access in operand order, even if two access the same tensor. Treating the union of their axis labels as one access could certify an axis that neither projection sufficiently covers.
3. **Prove the budget for each supply class.** Cut just before the next mark after `X−S` marks; mark loads and first creations of `U`. At most `X` distinct addresses are charged: at most `S` at entry and one new address per mark. A freely created product need not itself be charged. For a consumer whose `x` address was made earlier in this phase, its direct operand and the inputs at that making were resident at entry or loaded. Its destination was present at entry, loaded, or first created. Thus its four projections are charged. For every other consumer the product itself was present at entry or loaded; its three projections are charged. Locality here needs a production of the **address** before the use in the same phase: even if a stored copy was restored, the charged factor addresses for that word are the same.
4. **Count shared storage once.** For a nonempty set `E` of local consumer points, let `nᵣ` be the size of the address projection for role `r`. For each tensor `A`, let `N_A` be the number of addresses in the **union** of its roles' projections on `E`, and `w_A` the sum of those roles' weights. The coordinate cover gives the first inequality below; `nᵣ ≤ N_A` gives the second:

   $$|E|\ \le\ \prod_r n_r^{w_r}\ \le\ \prod_A N_A^{w_A},\qquad \sum_A N_A\le X.$$

   The last inequality follows from step 3: distinct tensor identities have disjoint logical addresses. Weighted AM–GM now applies to the **tensor** counts. Call the local cap $f_{\cup}(X)$. With $p_A=3w_A$ it satisfies $f_{\cup}(X)^3=X^5\prod_A p_A^{p_A}/5^5$, where $\sum_Ap_A=5$. If the four tensors are distinct this is the original `4X⁵/3125`; for `F=G` distinct from `T` it is `16X⁵/3125`. This is a relaxation, not an assertion that the unions or the cap are attained. No union of scalar address sets has to be enumerated to evaluate it: the coefficient uses tensor identities and rational weights.
5. **Convert the cap to physical traffic.** Incoming updates have three distinct tensors by the stated premises, hence cap `g(X)` as before. Granting each supply class the whole budget gives the mixed cap $c=\lfloor f_{\cup}(X)\rfloor+\lfloor g(X)\rfloor$. Use $c=\lfloor f_{\cup}(X)\rfloor$ alone only when every use is local at **this** `S,X`. The final consumer executes its `W` points exactly once. Each load is a transfer and a distinct mandatory store pays for each first creation. With a positive `c`, at least `ceil(W/c)−1` phases carry `X−S` marks; the last may also be full. Hence `Q ≥ max(Q₀,(X−S)(ceil(W/c)−1))`.

If the structural or coverage premises fail, omit both counts using the factors and give no `phase_local_holds` verdict. Preserve the independent three-projection count **with its existing scope and preconditions**. In 08 the compulsory floor still holds under every rule. This argument needs neither a new solver nor a change to the standalone three-projection interface.

## Testing and exit evidence

Exercise the public rule through [saved-prefix and coverage traces](../tickets/07-recomputation/01-replay-value-versions.md), [hand witnesses with signed numerical references](../tickets/07-recomputation/02-hand-schedules.md), and [independent exact-integer controls](../tickets/07-recomputation/03-phase-proofs.md). Publish research note 4: continuous cover, equality conditions and limitations; arbitrary-set projection inequality; physical charge conversion; then measured schedules at the same capacity. Update glossary terms, worked examples, historical notes' strict assumptions and project guidance **with** the implemented behaviour. Review this milestone before implementing [08 — automatic analysis](08-analyze-io.md).

**Out of scope:** choosing contraction paths, reassociating sums, searching for optimal spills or enumerating all traces with recomputation. Preserve this useful future comparison: for the one-step MTTKRP product let `R` be extra product executions. Marking all `P+R` gives the trace-dependent `Q ≥ 2498−R` at the stated size, `S=8, X=22`; it does not make 2,498 unconditional. A combined work/traffic objective is a later decision.

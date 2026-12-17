# Replay and bound a fixed contraction with selective recomputation

**Status:** built on 2026-12-17 and reviewed the same day; the review's fixes are the seven commits from `a527576` to `0b460a5`, and the milestone is closed. It was planned after [06 — close the upstream reproduction](../tickets/06-upstream-soap/04-close-remote-evidence.md). **Tickets:** [01 — Replay value versions](../tickets/07-recomputation/01-replay-value-versions.md) · [02 — Compare hand schedules](../tickets/07-recomputation/02-hand-schedules.md) · [03 — Prove rule-qualified bounds](../tickets/07-recomputation/03-phase-proofs.md).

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

## Testing and exit evidence

Exercise the public rule through [saved-prefix and coverage traces](../tickets/07-recomputation/01-replay-value-versions.md), [hand witnesses with signed numerical references](../tickets/07-recomputation/02-hand-schedules.md), and [independent exact-integer controls](../tickets/07-recomputation/03-phase-proofs.md). Publish research note 4: continuous cover, equality conditions and limitations; arbitrary-set projection inequality; physical charge conversion; then measured schedules at the same capacity. Update glossary terms, worked examples, historical notes' strict assumptions and project guidance **with** the implemented behaviour. Review this milestone before implementing [08 — automatic analysis](08-analyze-io.md).

**Out of scope:** choosing contraction paths, reassociating sums, searching for optimal spills or enumerating all traces with recomputation. Preserve this useful future comparison: for the one-step MTTKRP product let `R` be extra product executions. Marking all `P+R` gives the trace-dependent `Q ≥ 2498−R` at the stated size, `S=8, X=22`; it does not make 2,498 unconditional. A combined work/traffic objective is a later decision.

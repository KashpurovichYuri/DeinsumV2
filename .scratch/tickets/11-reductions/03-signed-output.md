# 11/03: Declare and replay the electronic result

**What to build:** Produce one `J − K` with the [declared exchange scaling](../../specs/11-reductions.md),
preserving optional observables.

**Blocked by:** [09/11](../09-analysis-and-ri/11-ri-cross-check.md), [11/01](01-partials.md).

**Status:** parked on 2026-12-26; before that, ready-for-agent

**Parked 2026-12-26.** `J − K` and its connected graph wait for RI; see the [engine plan](../../plans/soap-engine.md#parked).

- [ ] First check a small signed combination, then the shared-G, shared-H path. Check sign, coefficient, ordering, temporaries, liveness and final stores; reject missing and double scaling.
- [ ] Compare nonsymmetric and symmetric inputs with the pilot, including a half-integer and nonzero h. Check primary, diagnostic and Fock floors of 656, 720 and 720 at `(8,8,2)`.
- [ ] Demonstrate that separate consumers keep their required results. Do not transfer a threshold from the pair or infer a shared accumulator.

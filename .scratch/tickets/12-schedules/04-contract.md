# 12/04 · PAR-01: Specify a balanced distributed execution

**What to build:** State and check the [first parallel contract](../../specs/12-schedules.md#first-parallel-contract)
for an assigned set of consumer updates.

**Blocked by:** None for the model. Use [11's arithmetic](../../specs/11-reductions.md) for executable reductions.

**Status:** ready-for-agent

- [ ] Express one initial input owner, one required final owner, local product formation, permissible repetition, partial sums, exact cover of work and balance by consumer points.
- [ ] Define aggregate sends and maximum sends, separately from receives and local I/O. Provide a one-rank and a small two-rank example with explicit addresses.
- [ ] Identify which premises fail with replication, changed balance, communicated products or strict arithmetic. State sufficient local storage without equating it to projected demand.

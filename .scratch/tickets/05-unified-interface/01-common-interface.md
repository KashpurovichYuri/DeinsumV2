# 01: Run an ordered declaration through replay

**What to build:** One installable Python interface for declaring a program, inspecting its accesses, emitting grouped moves and replaying them.

**Spec:** [05 — Unified interface](../../specs/05-unified-interface.md)

**Blocked by:** None.

**Status:** complete. [Public walkthrough](../../../README.md#use-your-own-declaration) · [replay checks](../../../tests/test_replay.py)

- [x] An unfamiliar declaration runs without kernel-specific code and respects its declared reduction order.
- [x] A worked public example checks its output, reads, writes and peak; malformed addresses and illegal traces are rejected.

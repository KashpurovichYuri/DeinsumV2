# 01: Replay a saved or recomputed value under one declared rule

**What to build:** Replay the same ordered declaration under all, none or selected intermediate permissions, with measured extra work and an independent numerical result.

**Spec:** [07 — Execution rule](../../specs/07-recomputation.md#execution-rule)

**Blocked by:** [06/04 — Close the remote evidence](../06-upstream-soap/04-close-remote-evidence.md) (milestone sequence).

**Status:** done on 2026-12-16 in `2178cb3` and `2c56fed`, closed at `dcf406a`; reviewed on 2026-12-17 with no change to its cases.

**Evidence:** the cases are in [`tests/test_replay.py`](../../../tests/test_replay.py) and, for the candidate comparison, [`tests/test_schedules.py`](../../../tests/test_schedules.py); 92 tests passed at `2c56fed`, 13 more than before, and every value expected for these cases was reproduced. In the session the replay before 07 and the one after were compared under `False` on 156,892 traces: the same acceptance and counts throughout, and two changes of message only. `unfinished program` now names its first unfinished word, and 84 traces whose producer point was deleted report `nonresident operand` instead of `out-of-order read of unfinished`, because residency is now checked before version. The README table, the glossary and the docstrings of `exact.py` state the default rule, the output-once rule and the strict scope of the exact counts.

- [x] Normalize the rule once. Exercise the default, `False`, `{}`, omitted/false entries, `True` for one of two intermediates, and invalid keys/values. Snapshot mutable caller mappings. Verify equal rules give equal trace decisions, including on programs with no intermediates. Pass the same rule through supplied-candidate comparison; check numerical outputs, transfers, peak and `Replay.updates`.
- [x] On a two-step intermediate `h`, test `H0; store h; H1; drop h; load h; H1` as part of a complete trace. A saved prefix can feed the repeated suffix only under permission. Conversely, `H0; H1; store h; H0; consume h` must fail: the resident prefix is not complete. Check final-store versions even if a partial has the same numerical value as the result.
- [x] For scalars `x=a*a; u=x*a; t=u*a; y=x*t`, output only `y` and allow only `x` to repeat. At `a=2`, replay `load a; x; u; drop x; t; drop u; x; drop a; y; store y`: output 64, one load, one store, peak three, five updates. The independent strict compulsory-traffic threshold is four words.
- [x] Protect a value with two different consumers, one repeated; the repeats cannot replace the other use. For `x=a*b; y=x*c; dead=d*e`, executing `x,x,y` and storing `y` must fail despite the correct output and executed count. Test a discarded intermediate whose protected operand is subsequently unavailable: reject the unmet dependency rather than inventing a reload.
- [x] Retain strict repeated-update, reduction-order, premature-drop and capacity rejection tests under `False`. Document the new default, output-once rule and strict scope of exact order counts in the public examples and vocabulary.

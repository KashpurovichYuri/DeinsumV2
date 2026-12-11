# 02: Recover the exact and tiled results

**What to build:** Use the indexed statement in search, tiling and the GEMM
projection bound. The schedule policies are independent of operand names.

**Spec:** [02 — Indexed GEMM](../../specs/02-indexed-gemm.md)

**Blocked by:** [01: Indexed replay](01-indexed-replay.md).

**Status:** complete. [Search and witness](../../../tests/test_exact.py) · [schedule comparisons](../../../tests/test_gemm.py)

- [x] Recovered peaks 6:400, 7:1544, 8:504, 9:72 and replayed both six-word witnesses.
- [x] The unequal-extents tile traces correspond address-for-address under
  transposition; each costs 35 reads and six writes with eight fast words.
- [x] The finite bound uses tensor projection sizes inferred directly from extents.

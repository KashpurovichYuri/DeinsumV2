# 09/05: Check the dense reference with explicit index sums

**What to build:** An independent executable T and one-iteration reference
on the [benchmark cases](../../specs/09-analysis-and-ri.md#shared-cases).

**Blocked by:** [09/04](04-benchmark.md).

**Status:** closed on `ri_tjk_pilot` at `f7fcd9b`. One review on both axes read `4f2e50a..98ffa1a` and a confirmation read `98ffa1a..cd41aa5`; their corrections are in `05b9a00`, `d41ced6` and `f7fcd9b`.

- [x] Compare NumPy contractions with independent index loops on `(1,1,1)`, `(3,5,2)`, `(4,2,3)`. Verify `G,V,J,H,K,Y` individually, a supplied-G start and `h+Y`. Keep package declarations, planning and replay out of both references.
- [x] Catch `G[s,m,P]` substituted for `G[m,s,P]` on nonsymmetric data. On physically symmetric data compare the literal RI equations with the shared-H formula.
- [x] Include a half-integer K, a sign error detector, a nonzero h and documented tolerances on nonexact data. Check raw vs transformed values with `X=L Lᵀ` on a tiny matched input.
- [x] Archive commands, seed, versions, precision, expected outputs and the first mismatch if any.

## Decisions

The reference is [`reference.py`](../../../benchmarks/ri/reference.py), beside the cases it reads, and the [reader guide](../../../benchmarks/ri/README.md#reference-values) documents it. It takes a loaded case and imports neither the installed package nor NumPy when it is imported; `numpy_contractions` brings in NumPy when called. Its [tests](../../../tests/test_ri_reference.py) are in the main suite. The five that need NumPy skip where it is absent, as the SciPy test does.

| Pinned source inspected | Decision and check |
|---|---|
| [`einsum_to_sdfg.py`, lines 495–528](https://github.com/spcl/dace/blob/7688e07e522aaeeae91d216bd856d3fcfa2b9a97/dace/transformation/estimator/soap/einsum_to_sdfg.py#L495-L528) | **Adopt** a seeded self-check of what the code produces against a reference. **Adapt** the data and the verdict: signed integer-valued fixtures and each case's declared tolerance, zero on exact data, inside the suite rather than NumPy's default `allclose` in a `__main__` block. |
| [`deinsum.py`, lines 375–377](https://github.com/spcl/dace/blob/7688e07e522aaeeae91d216bd856d3fcfa2b9a97/dace/transformation/estimator/soap/deinsum.py#L375-L377) | **Adapt** the report. The first disagreement names its stage, tensor and index with both values, where the generated code asserts and prints a norm. |
| The `ref = A @ B + C @ D` and `oe.contract` of the first lines | **Replace** the reference. Upstream checks one library contraction against another. Here one reference evaluates Eqs. 6–10 as written index loops in exact rational arithmetic, and the other runs the case's declared subscripts. |

**Notation.** The loops use the contract's index names: `m, n, r, s` are AO indices, `b, c` raw auxiliary, `p` transformed auxiliary and `i` occupied. Each tensor is addressed by its stored axis labels, so `G[r,s,P]` of Eq. 9 is asked for as `G(m=r, n=s, p=p)`. A tensor stored under other axes gives the same values.

**Where the reading departs from the paper.** The contract's exchange factor reads one integral the same way in both of its slots. Eq. 10 as printed reads the second slot as `(~P|ρν)`, with the AO indices exchanged, which is the same only when the integral is symmetric in them. `index_sums(case, exchange="printed")` gives the reading as printed, for Eqs. 7 and 10; the shared reading is the default and the one the cases declare.

## Expected outputs

Seed 42, FP64 inputs, sums exact. `Y = J − K` on the three small shapes:

| Fixture | `Y` |
|---|---|
| `unit` | `3/2` |
| `odd` | `−179/2 −1/2 47/2` · `85/2 −19 5/2` · `15/2 29/2 −89` |
| `unequal` | `−69 −2 −42 29/2` · `2 −17 6 −15/2` · `−22 16 −52 21` · `73/2 −27/2 37 −24` |

Each row of a cell is one AO index. On `odd`, `J` is `20 −35 11` · `8 15 −8` · `−5 4 13` and `K` is `219/2 −69/2 −25/2` · `−69/2 34 −21/2` · `−25/2 −21/2 102`.

**Half-integer K, sign and h.** At `unit`, `V = −2`, `J = 2`, `H = −1`, `K2 = 1`, `K = 1/2`, `Y = 3/2` and `F = 5/2`, worked by hand from `G = −1`, `D = 2`, `C = 1` and `h = 1`. There `J + K` would be `5/2`. No integer fixture has `J = K` or `h = 0`, so a reversed sign or a missing core Hamiltonian changes the observable on each.

**Orientation.** On `symmetric` every tensor is the same under the shared and the printed reading, on the `iteration` and the `raw` route. On `odd` the readings differ from the exchange sum on: `K2[0,0]` is `219` shared and `−8` as printed, which is not even nonnegative.

**Raw against transformed.** With the supplied `G = B L` and `X = L Lᵀ`, the raw routes give the transformed `J`, `K2`, `K` and `Y` exactly on all six fixtures.

**Tolerances.** The five integer fixtures agree with NumPy with no tolerance, and so does `rounding`'s transform. On `rounding`, whose declared tolerance is `atol = rtol = 1e-12`, NumPy's first disagreement without a tolerance is `V[0]`: exact `−0.08` against `−0.07999999999999999`. Its largest error is `3.0e-17` at `F[8]`, which is `2.3e-5` of that value's tolerance. A value exactly at `atol + rtol |expected|` agrees.

**First mismatch.** None under the declared tolerances on any of the 90 sequential cases. A value that is NaN or infinite is named as the first mismatch, whatever the exact value.

## Reproduce

From the repository root. The first three need no package import.

```sh
python -m unittest tests.test_ri_reference -v
python -EBS -m unittest tests.test_ri_reference   # the comparisons that need NumPy skip
python -EBS -m unittest tests.test_ri_cases       # the reader guide's two blocks
PYTHONPATH=src python -B -m unittest discover -s tests -v
```

## Verification

| Check at `f7fcd9b` | Result |
|---|---|
| Python 3.12.9 with NumPy 2.2.3, from the repository root: `PYTHONPATH=src python -B -m unittest discover -s tests -v` | All **338** passed, none skipped. |
| `python -m unittest tests.test_ri_reference` on Python 3.12.9 with NumPy 2.2.3, on 3.10.20 with 2.0.2 and on 3.10.22 with 1.23.5 | **23** passed on each: the tests and the reference's three docstring examples. |
| `python -EBS -m unittest tests.test_ri_reference` on the same three interpreters | 22 run on each: 17 passed and the 5 that need NumPy skipped, so the exact sums ran with site packages disabled. |
| `python -EBS -m unittest tests.test_ri_cases` on Python 3.12.9 and 3.10.22 | 23 passed, the reader guide's two blocks among them. |
| One wrong reading per copy of the tree: a transposed integral in each equation, the half factor omitted or applied twice, `J + K`, `F = Y`, a diagonal exchange sum, the as-printed reading collapsed into the shared one four ways, an exclusive tolerance, an index off by one, a tolerance without its relative part, a wrong storage order, and a non-finite value treated as agreeing | Twenty-one edits of the implementing session and twelve re-applied from the two reviews, each caught by a named test. The lists are not kept. |
| `G[s,m,P]` substituted for `G[m,s,P]` in the shared factor | NumPy still agrees on `symmetric` and `unit`, and disagrees on `odd`, `unequal`, `eight` and `rounding`. |
| All sequential cases: six fixtures, thirteen routes and fifteen cases each | 90 agree under their declared tolerances and 76 with none, in 0.3 seconds. The exact ones are the integer fixtures' cases and `rounding`'s transform, whose `G = B L` has no rounding. |
| Type checker | None ran: none is installed. |

## Review

Two independent reviewers read `4f2e50a..98ffa1a`, one per axis. The Spec reviewer wrote its own implementation of Eqs. 5–10 from the paper alone and compared 1,248 tensor records, the 732 of the 126 published cases under the shared reading and the 516 of the 90 sequential cases as printed; none differed. Of its 40 single-value edits one survived, a transposed reading of the supplied metric, which no published fixture can show because each supplies a symmetric one. The Standards reviewer made 264 further edits; six survived the whole suite. The corrections are in `05b9a00`, where each survivor is caught by a named test. Neither edit list is kept.

**Spec.** Every checkbox held, and every equation matched the paper index by index: both exchange readings, the half factor applied once, `Y = J − K` and `F = h + Y`. Three figures in the records did not reproduce as written. The cases exact with no tolerance were undercounted, `rounding`'s transform being one; the site-packages-disabled run was said to pass tests it skips; and the 09/04 follow-up had held fewer fixture kinds than it said. The loops follow the declared reduction order and nothing checked it; that is now said, in the module and the guide.

**Standards.** The tolerance test passed with its relative part scaled by the value under test and with the two tolerances swapped. The as-printed exchange sum was held on its diagonal only, so either factor could come first. The NumPy record's axes and shape were compared by nothing. The supplied inverse metric could be read transposed, because every fixture supplies a symmetric one. A split case's record was stated and not held, and two reader refusals were given by conditions no test reached. Each now has a test that catches the edit. In the sequential controls the label test carried a second claim under its name and is two tests.

**Confirmation.** Both axes then read `98ffa1a..cd41aa5`. Each of the survivors above fails a named test, the three functions compute what they did before the follow-up on all 90 cases, and every figure the records give reproduces on the three interpreters. That round left three figures in this record wrong as written and two claims sharing a test's name; both are corrected in `f7fcd9b`. Left as committed: the subject of `05b9a00` names three changes where the rule asks for one or two, and its body does not name the splitting of a test in the sequential controls.

Several machine restarts interrupted this work and its reviews. What each review found is recorded here; the reviewers' scratch copies and edit lists were lost each time.

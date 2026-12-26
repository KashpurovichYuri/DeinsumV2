# Dense RI cases · `dense-ri-v2`

Use the same inputs and accounting for the pilot, package and isolated
upstream runs. The [manifest](manifest.json) names the requested path and
the [fixtures](fixtures.json) supply the data. Neither is evidence about
what a particular analyzer did. See [spec 09](../../.scratch/specs/09-analysis-and-ri.md#benchmark-contract)
for the equations and [09/04](../../.scratch/tickets/09-analysis-and-ri/04-benchmark.md)
for the revision and checks.

From the repository root, even with site packages disabled:

```python
import json
from benchmarks.ri.cases import load_case, compulsory_words, require_match

case = load_case("eight")  # supplied G, one observable Y
assert compulsory_words(case) == 656
record = json.loads(json.dumps(case))
require_match(case, record)
```

For an isolated checkout, copy this directory and put it on `PYTHONPATH`
to import `cases` directly. Store the resolved case as JSON alongside the
implementation revision, actual operands and aliases, chosen path, solver
and run results. `require_match` checks the **case** against its published
definition and the other case, including the actual values. Keep JSON
field types and number representations as published; key order is immaterial.
Check the execution against the requested case independently. Use a new
revision when changing a case's meaning or inputs.

## Choosing the boundary

`load_case(fixture, route="iteration", *, iterations=1, ranks=1, placement="supplied")`
returns a fresh JSON-compatible dictionary. `shape` is `[n,a,o]`: AO,
auxiliary and occupied extents. A stage maps local tensor names to entry
and exit identities. Its other names are local intermediates. Each identity
denotes one logical tensor, even when used in multiple operand slots. Different
identities are distinct even when equal in value. Convert each flat input
**once** to FP64 in C order and use that tensor's `shape`. For example,
`case["inputs"]["G"]["shape"]` is `[n,n,a]` and `G[m,s,P]` is at
`(m*n+s)*a+P`. Use that same array in every operand slot that names `G`.
The result subscripts after `->` give each contraction's storage axes,
including those of supplied `G`. The reader refuses two definitions that
give one result different subscripts, on any route and even where the
extents coincide. It does not compare an operand's subscripts or a layout
that only one definition gives. The manifest's `axes` table covers only
tensors without a defining contraction, and nothing checks those rows.

| Route | Entry → observable exit | Charge |
|---|---|---|
| `transform` | `B,L → G` | T alone, `R=0` |
| `iteration` | `G,D,C → Y` | One `Y = J − K`, excluding T |
| `pair` | `G,D,C → J,K` | Both physical outputs |
| `fock` | `G,D,C,h → F` | `F = h + Y`, including the extra input |
| `TJ`, `exchange` | `G,D → J` or `G,C → K` | One physical component |
| `TK`, `TJK` | `G,C → K2` or `G,D,C → J,K2` | Unscaled diagnostics, `K2 = 2K` |
| `J`, `K`, `JK` | `B,D,X → J`, `B,C,L → K2` or their union | Raw diagnostics, also unscaled |
| `full` | `B,L` then `D,C` per iteration → each `Y` | T once, store `G`, then read it in each iteration |
| `raw` | `B,L,X` and `D,C` per iteration → each `Y` | Read supplied `X` for Coulomb and `L` for exchange; no T |

`full` and `raw` support one or two iterations in this revision. The second
uses `D2,C2` and produces `Y2`. Charge each stage separately with empty fast
memory and final stores to slow memory. `invariant` names inputs assumed
fixed across iterations. `retain` names data kept in slow memory because a
later stage reads it, not an intermediate kept in fast memory as the
glossary's *retain* does: `full` carries `G` from T even for one iteration,
while `raw` carries `B,L,X` only for two iterations. Carried data leaves the
route's observables unless the last stage stores it too. This corrects
`dense-ri-v1`, which listed those three inputs as retained even for a single
raw stage.

Changing `B` or `L` invalidates `G` and requires new setup;
changing `L` also requires a matching `X`. Generating integrals, factoring
the metric and preparing `X` are outside the measured stages. Input values
for supplied `G` are fixture data, not a free transform on `full`.

`compulsory_words` checks the published case and counts required input reads
and output stores only for one sequential stage on one rank, refusing a
case whose fast memory is not empty at entry. It proves
neither attainability nor the memory needed. Equal floors, as the diagnostic
pair and the full Fock build have, imply neither equal liveness nor equal
thresholds, and a one-output run does not promise one local accumulator.
Until stage 11 declares coefficients and a signed result, compare the
installed package only on the declarations it can express.
`S=8` is a comparison capacity in scalar words per rank; `M=null` means
no RAM limit was specified. The default has one rank, supplied inputs,
ordered reductions and no recomputation. `reduce` lists the reduction
indices outermost first; `p` in a subscript denotes `P`, not rank count.
The shared `H` uses `G[m,s,P]` even on nonsymmetric data. Only the `K` step
applies the half factor. Expressions are labels, not executable code.

For `iteration`, `ranks=2,3,4` selects the auxiliary split: each half-open
`G_slices[r]` is a range of `P`, possibly empty, and the earlier ranks take
the remainder. Each rank needs complete `D,C` and must receive the full
output. `supplied` starts there for inputs;
`charged` starts all inputs at rank zero and charges scatter and replication
separately. These cases permit regrouping for partial sums. They specify
placement, not a collective or a communication count.

## Reference values

[reference.py](reference.py) evaluates the paper's equations on a case as written
index loops, exactly for every fixture, with NumPy as a second opinion. Importing
it loads neither NumPy nor the installed package, and `index_sums` needs
neither; `numpy_contractions` brings in NumPy when it is called.

```python
from fractions import Fraction

from benchmarks.ri.cases import load_case
from benchmarks.ri.reference import index_sums

sums, = index_sums(load_case("odd", "fock"))
Y = sums["Y"]  # axes "mn": every exact value of the one observable, in C order
assert Y["shape"] == [3, 3] and Y["values"][0] == Fraction(-179, 2)
```

`index_sums(case)` returns one record per stage, each mapping the tensors the
stage's path names to their axes, shape and exact values. A case split over
several ranks gives the values of the whole problem. With `exchange="printed"`
the second exchange factor of Eqs. 7 and 10 reads its integral with the AO
indices exchanged, as the paper prints it; the record's own `H` stays the
shared factor. The shared reading is the default, and the two agree only on
data symmetric in its AO indices. `numpy_contractions(case)` returns the same
record from the case's declared subscripts. `first_mismatch(expected, actual,
arithmetic)` names the first value outside `atol + rtol |expected|`, or
returns `None`; it compares values only. Neither reference checks a declared
reduction order: exact sums do not depend on it, and NumPy chooses its own.
The [tests](../../tests/test_ri_reference.py) compare the two references;
[09/05](../../.scratch/tickets/09-analysis-and-ri/05-reference.md) records the
outcome.

## Reproducing the fixtures

`unit`, `odd`, `unequal` and `eight` have shapes `(1,1,1)`, `(3,5,2)`,
`(4,2,3)` and `(8,8,2)`. Each restarts `numpy.random.default_rng(42)`.
The generator draws `B` in `[-1,1]`, then `D,C,h,D2,C2` in `[-3,3]`;
an all-zero `h` gets `h[0,0]=1`. Unit lower bidiagonal `L` has subdiagonal
`−1`, keeping `G=B L` and `X=L Lᵀ` in range. `symmetric` mirrors the
upper AO triangles of the odd fixture before transformation. `rounding`
divides its nonsymmetric draws by ten before transformation. `odd` is the
nonsymmetric orientation discriminator, `symmetric` its physically symmetric
control, `unit` the odd unscaled exchange sum with a nonzero `h`, and
`rounding` the nonexact data. Compare exact cases with zero tolerance and
the latter with
`|actual − expected| ≤ atol + rtol |expected|`, both tolerances `1e-12`.
Tolerance for a numerical check does not grant reassociation.

```sh
python benchmarks/ri/generate.py   # NumPy required only here
git diff --exit-code -- benchmarks/ri/fixtures.json
python -BS -m unittest -v tests.test_ri_cases
python -BS -m doctest benchmarks/ri/cases.py
```

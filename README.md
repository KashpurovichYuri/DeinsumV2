# DeinsumV2

DeinsumV2 analyzes **sequential data movement** for declared loop nests and tensor contractions. Given a program and a fast memory of `S` scalar words, it computes a lower bound, tries a family of schedules on request and checks each trace by independent replay. Inputs start in slow memory, fast memory starts empty and the cost is reads plus writes.

**Current milestone — SOAP Table 2 (A3–A6).** The independent source
ledger checks 21 declarations. Exact symbolic certificates derive eight
algebraic matches on declared models, including boundary-corrected Jacobi,
reduced LU and 2MM/3MM (compute-once and recursive mixed supply with
native intermediate recomputation in the long-reduction regime).
Three are transformed controls;
triangular SYRK and Cholesky have weaker certified coefficients,
with matching native whole-program schedules on specified growth families.
The [extent envelope](#derive-extent-aware-bounds) checks active size
regimes. A pair-affine image primitive is available; fresh coordinate covers and half-covered binary forests support arbitrary
rank. [Physical streamed tiles](#plan-and-replay-physical-tiles) now
produce independently checked schedules and attain leading GEMM and
supported bundled-product asymptotics. General affine integration,
SDG/vertex-level supply and general attaining schedules remain open.
Full PolyBench coverage is deferred.
See the [capability and scope matrix](papers/notes/capabilities.md),
[research note index](papers/notes/README.md) and [architecture review](papers/notes/architecture-validation.md).

- [Run an example](#run-the-examples) or [declare a program](#use-your-own-declaration).
- [Check the Table 2 results](#soap-table-2) and [work through the symbolic derivation](papers/notes/soap-table2.md#derive-three-continuous-terms).
- [Read the review and roadmap](papers/notes/soap-table2.md) or look up the [model and terminology](GLOSSARY.md).

## Run the examples

From the repository root in a Python 3.10+ environment, run

```sh
python -m pip install -e .
python -m deinsum gemm
python -m deinsum fusion
python -m deinsum mttkrp
python -m unittest discover -s tests -v
```

The installed package uses the standard library. Run `python -m pip install -e '.[solver]'` to enable the optional SciPy/HiGHS cover proposer. The [DaCe reproduction](repro/upstream-soap/README.md) has a separate environment.

### Compare a bound with a schedule

```python
from deinsum import analyze_io, gemm, replay, tile_gemm_output

p = gemm(8, 8, 8)
s = 8
report = analyze_io(p, capacity=s)
ref, = report.soap_reference
run = replay(p, None, s, tile_gemm_output(p, 2), recomputation=report.recomputation)

assert p.compulsory == 192
assert (ref.count.budget, ref.count.value) == (24, 368)
assert report.bounds.lower_bound == 374
assert (run.peak, run.traffic) == (8, 576)
```

The continuous GEMM expression gives about **362.04** here. The finite proof at partition budget `X = 3S` gives **368**. Searching integer budgets improves the lower bound to **374** at `X = 19`. A 2×2 output tile fits in eight words and moves **576**. Thus the optimum for this declaration lies between 374 and 576. `X` is a proof parameter. Only `S` is available to the schedule.

<details>
<summary>Worked examples and tiny exhaustive searches</summary>

| Walkthrough | Compare |
|---|---|
| [GEMM](papers/notes/gemm.pdf) | The tiny peak histogram over 2,520 legal orders and a six-word, 12-transfer witness. At size eight and capacity eight: the phase count bounds every schedule below by 368 at budget 24 and by 374 at the strongest integer budget 19; the tiled schedule moves 576. |
| [Two-statement fusion](papers/notes/fusion.pdf) | Storing the intermediate versus consuming it immediately. With all extents two, 14 transfers are attainable at six words; an independent enumeration checks 3,516 attaining orders out of 92,400. Making `h` again does not help this single consumer: a redundant pass adds two updates and no read, and making `h` again after a split costs 24 transfers against 22 for storing and reloading it. |
| [MTTKRP](papers/notes/mttkrp.pdf) | With all extents two: 20 transfers at eleven words and 21 at ten under either rule, and eleven is the threshold under both by an exhaustive search at these extents. At all extents eight and capacity eight, three phase counts bound traffic below by 2,498 for every trace that makes each `x` once, by 1,551 for every trace, and by 3,212 only for a trace whose every consumed `x` is made in its consumer's counting phase, a premise that none of the compared schedules meets. [Research note 4](papers/notes/recomputation.pdf) derives the three counts and proves that the compulsory-traffic threshold is the same under both rules whenever each intermediate word is read by at most one update, a premise MTTKRP lacks. Of the hand schedules that `python -m deinsum mttkrp` compares, storing `x` and tiling `u` 2×2 moves 5,248 at capacity eight and making `x` again in a 4×1 box moves 5,312 there; a schedule that makes `x` again first wins at ten, loses at eleven and twelve, and wins at every capacity tried from thirteen up. |

</details>

## SOAP Table 2

[SOAP (SPAA 2021), §7, Table 2](https://doi.org/10.1145/3409964.3461796) reports **leading terms** for 30 PolyBench kernels and eight other workloads. Eight PolyBench names have related controls here. Some controls change the domain, the update order or the dependency graph. A passing declaration check only establishes agreement with the specified loop model.

```sh
python papers/notes/table2_rows.py
python -m unittest tests.test_controls.Table2RowTests tests.test_table2_rows
```

The first command compares **21 declarations**, including variants and auxiliary examples, against hand-written loops, independently stated initial inputs and outputs, and compulsory traffic. The second also checks finite reports. The [row-by-row comparison](papers/notes/soap-table2.md#table-2-targets) separates the paper, the pinned DaCe tests and native evidence.

| Paper kernel | Native declaration | What the result covers |
|---|---|---|
| GEMM | `gemm(rows, cols, depth)` | Fresh output, unit product coefficient, ordered reduction. The PDF prints `2N²/√S`. The derivation and the [DaCe record](repro/upstream-soap/observed/gemm-open/summary.md) give `2N³/√S` for square matrices. |
| 2MM | `two_mm(i, j, k, l)` | A [native joint proof](papers/notes/joint-products.md) derives `4N³/√S` at equal sizes under compute-once and under [shallow mixed supply](papers/notes/joint-mixed-supply.md) with native intermediate recomputation in the long-reduction regime; full vertex-level replay remains open. |
| 3MM | `polybench_three_mm(i, j, k, l, m)`, `three_mm(...)` | The source graph forms two independent products before the last one. The legacy left chain is a separate control; equal dimensions hide the difference. The joint compute-once proof gives `6N³/√S` for both; the [recursive supply proof](papers/notes/recursive-supply.md) preserves that bulk coefficient for both under native intermediate recomputation. |
| SYRK | `syrk(m, n)`, `triangular_syrk(m, n)` | The square has a phase count. The dedicated projection proof gives the weaker term `MN²/√(2S)` for the in-place triangle. |
| SYMM | `symm(m, n)` | The dense control uses all of `A`. PolyBench reads one triangle and updates several outputs per loop nest. |
| TRMM | `trmm(m, n)` | A fresh triangular sum with `k ≤ i`. The pinned in-place nest reads future rows of `B` and is outside the current version rule. |
| LU | `lu(n)` | Trailing updates only. The projection certificate derives `2N³/(3√S)`. No pivot operations or divisions. |
| Cholesky | `cholesky(n)` | Off-diagonal dot products with `k < j < i`. The projection certificate gives `N³/(3√(2S))`. No division, diagonal reduction or square root. |

The older finite group report still withholds the new dedicated version and joint proofs. Use the proof-only `analyze_certified` selector or the explicit certificate APIs below; they do not silently alter the default execution scope. The [pinned PolyBench/C sources](repro/polybench/README.md) define the loop nests. The paper's Example 1 and the fixed-tap filters test the model separately.

## Derive a symbolic statement

`analyze_symbolic` accepts the same `Program` as replay. It derives the exact
domain volume, rectangular access images, certified fractional cover,
grouped charges, stationary budget (or limiting branch) and the continuous
work/intensity expression, with no kernel-specific formula lookup.

```python
from fractions import Fraction
from deinsum import analyze_symbolic, gemm

proof = analyze_symbolic(gemm(8, 8, 8), dimensions={"i": "N", "j": "N", "k": "N"})
assert str(proof.volumes[0].work) == "N^3"
assert proof.cover.weights == (Fraction(1, 2),) * 3
assert proof.budget_factor == 3
assert proof.term.enclosure({"N": 8, "S": 4}) == (512, 512)
assert proof.finite_bound(4).value == 511
assert proof.extent_violations(81) == ("i", "j", "k")
```

The continuous term is `2N^3/S^(1/2)`, not a finite traffic certificate.
Dimension aliases specify equal extents; equal sampled sizes alone do not.
A `Program(..., dimension_aliases={"i": "M", "k": "M"})` stores the
relationship with the declaration; caller aliases may rename or merge groups
but never split a declared equality. The symmetric and triangular controls
store these relationships in their builders.
The equality box is only an unrestricted continuous candidate. The finite
method retains rounding, the last-phase correction and the compulsory
floor. Use the extent envelope below to account for dimension limits.

Run `python papers/notes/table2_symbolic.py` for exact algebraic comparison:
eight matches on declared models, two known weaker bounds. The cubic GEMM
corrects the printed exponent; square SYRK, dense SYMM and fresh TRMM are
transformed controls. Jacobi-1D requires the bulk regime, and LU/2MM/3MM
are reduced source declarations. See the [capability matrix](papers/notes/capabilities.md).

### Certify in-place and joint phases

For in-place versions and matrix-product forests, use the dedicated
certificates (the default `analyze_io` interface remains unchanged):

```python
from deinsum import analyze_projections, analyze_joint_products, lu, two_mm

lu_proof = analyze_projections(lu(8))
assert str(lu_proof.candidates[0].term.leading) == "(2/3*N^3)*S^(-1/2)"
joint = analyze_joint_products(two_mm(8, 8, 8, 8), dimensions=dict.fromkeys("ijkl", "N"))
assert str(joint.term) == "(4*N^3)*S^(-1/2)"
assert joint.finite_bound(8).scope.made_once == ("X",)
```

### Certify mixed supply with recomputation

For native intermediate recomputation in shallow product graphs:

```python
from deinsum import analyze_joint_supply, two_mm

mixed = analyze_joint_supply(two_mm(8, 8, 8, 8))
bound = mixed.finite_bound(8, budget=24)
assert bound.scope.covers(frozenset({"X"}))
assert bound.lineage_marks == ("X",)
```

The [mixed supply proof](papers/notes/joint-mixed-supply.md) specializes
depth-dependent class caps and marks one causal lineage per address.
The [recomputation contracts](papers/notes/recomputation-contracts.md)
note distinguishes native intermediate restart from repeated
vertices of a final array and records the 2020 LU derivation.

### Certify recursive supply on product forests

A reducing intermediate may itself consume a local intermediate.
Use the shared incidence-forest rule to derive all such local supply
classes and their exact finite budget:

```python
from deinsum import analyze_recursive_supply, three_mm

p = three_mm(8, 8, 8, 8, 8)
proof = analyze_recursive_supply(p, dimensions=dict.fromkeys(p.extents, "N"))
assert str(proof.bulk_term) == "(6*N^3)*S^(-1/2)"
assert proof.finite_bound(8).value == 722
assert proof.finite_bound(8).scope.covers(frozenset(p.intermediates))
```

The [recursive proof](papers/notes/recursive-supply.md) covers chains,
forks, fan-out and shared immutable inputs whenever the bipartite
statement/storage incidence graph is a forest. Finite coefficients
are derived from reduction depths; the bulk term additionally
requires long reductions and sufficient work. The half-cover rule
works for arbitrary index bundles, including batch axes and depth-one
outer products (finite cap only). Incidence cycles, non-half-covered
or n-ary groups and multiwriter versions require separate proofs.
The same certificates can count only selected statements of the
original SDG, retaining original exports, inputs and compulsory
traffic. For example, `analyze_recursive_supply(p, statements=("Y","C"))`
expands external intermediate producers without counting their work;
`expand_imports=False` instead requires those imports made once.

The [version proof](papers/notes/version-projections.md) checks finalization
and overlapping role unions. The [joint proof](papers/notes/joint-products.md)
counts all updates at one shared phase budget under compute-once, without
summing overlapping I/O bounds.

### Select certified finite bounds

Use the proof-only entry point to select the strongest applicable
finite candidate at the requested capacity. It keeps unsupported
rules, scope rejections and original witnesses inspectable without
running schedule search.

```python
from deinsum import analyze_certified, three_mm

p = three_mm(8, 8, 8, 8, 8)
mixed = analyze_certified(p, 8)
strict = analyze_certified(p, 8, recomputation=False)
assert (mixed.lower_bound, mixed.selected.method) == (722, "recursive supply")
assert (strict.lower_bound, strict.selected.method) == (994, "joint compute-once")
```

The [selection contract](papers/notes/proof-selection.md) also adapts
legacy covers, extent and version proofs, and strict physical sweeps.
Pass `all_groups=True` to enumerate every existing connected SDG
group and try proper product subgroups with expanded or protected
imports; the whole-forest rule does not need that combinatorial search.
The original `analyze_io` continues to offer its existing reference
and schedule families.

### Declare multiple writers and analyze full LU

Use independently named statement IDs when several operators share
one physical array. The separate ordered-version model handles
scaling plus GEMM, the 2020 paper's two-stage unpivoted LU, and full
right-looking lower Cholesky. It derives exact stage work and checks
sources, physical overwrites and memory.

```python
from deinsum import (ordered_lu, analyze_ordered_projections, compile_versions,
                     trace_ordered, replay_ordered)

p = ordered_lu(16)
proof = analyze_ordered_projections(p, "update")
assert str(proof.candidates[0].term.leading) == "(2/3*N^3)*S^(-1/2)"
assert compile_versions(p).compulsory == 496
bound = proof.finite_bound(8, exact_compulsory=True)
run = replay_ordered(p, None, 8, trace_ordered(p, 8))
assert bound.value == 654 <= run.traffic
```

The [ordered-writer proof](papers/notes/ordered-writers.md) checks the
terminal factor roles against **all** possible writers, using their
domains and shared outer-loop order. Its symbolic cap and work do not
enumerate updates; the optional exact compulsory floor and physical
replay use a finite version graph. This is a separate strict contract,
not arbitrary vertex recomputation. It is integrated into
`analyze_certified` alongside the new vertex-address-union proofs. Full Cholesky retains the known
weaker constant; no source-equivalence or parallel-optimality claim.

### Analyze a new einsum (Deinsum-style input)

Declare arbitrary-rank binary contractions without a hand-coded kernel,
select a path, and analyze the resulting SDG:

```python
from deinsum import declare_einsum, propose_tile_seeds

d = declare_einsum("ij,jk,kl->il", dict(i=20,j=30,k=40,l=50))
report = d.analyze(64, recomputation=False, all_groups=True)
assert report.lower_bound == 15196
assert {s.statement for s in propose_tile_seeds(report)} == {"tmp0","result"}
```

Pass explicit current-operand path pairs or `path="optimal"` with
the optional `einsum` extra (opt_einsum arithmetic-cost search, not I/O).
The default is a left fold. The [frontend note](papers/notes/einsum-front-end.md)
documents supported syntax, shape-only path lowering and limits.

### Choose the version-level recomputation contract

```python
from deinsum import analyze_certified, ordered_lu

p = ordered_lu(100)
physical = analyze_certified(p, 16)
vertex = analyze_certified(p, 16, contract="vertex")
assert physical.lower_bound == vertex.lower_bound
assert not vertex.exact_compulsory
```

For a regular Program, omit the contract to retain the native
intermediate-recomputation model or choose `contract="physical"` or
`contract="vertex"` to adapt it to the ordered declaration. By default
ordered analysis uses a conservative individual-image compulsory floor;
`exact_compulsory=True` explicitly builds the finite graph and checks
mandatory simultaneous slots and reference sources. Symbolic analysis
does not prove arbitrary reference source legality. A missing capacity witness without this
opt-in is not a feasibility claim. `replay_vertices` checks repeated
operations against their exact predecessor versions and records actual
occurrences. The [vertex proof](papers/notes/vertex-projections.md)
derives address-union and selected final-lineage caps. The separate first-terminal-role proof now derives the same LU term
under fixed-CDAG vertex repeats, without transferring strict-only scope.
Multiwriter group supply is still open.

### Propose tile geometry independently of schedules

The continuous phase equality box is not a fast-memory tile.
The geometry adapter specializes available certified boxes without
constructing an order, testing peak or changing the lower bound:

```python
from deinsum import analyze_certified, gemm, propose_tile_seeds

analysis = analyze_certified(gemm(8, 8, 3), 16)
seed, = propose_tile_seeds(analysis)
assert seed.sides == (("i", 4), ("j", 4), ("k", 3))
assert seed.extent_adjustments == ("k",)
```

The [tiling architecture](papers/notes/tiling-architecture.md) explains
how physical tile policies and order lowering consume seeds, how
independent replay checks legal capacity and traffic, and why the
distributed outer domain belongs to a separate decomposition stage.
The existing schedule families remain available; the adapter
also derives eligible per-stage seeds from singleton group and ordered
coordinate certificates, but does not itself construct physical tiles.

### Plan and replay physical tiles

For fresh rectangular coordinate stages, the separate planner constructs
a concrete integer materialized-stage streaming policy. It derives a
sufficient footprint and traffic upper bound before any trace enumeration.
The independent trace lowering and replay check that claim:

```python
from deinsum import analyze_certified, gemm, plan_streamed_tiles, replay_streamed_tiles

selection = analyze_certified(gemm(8,8,8),16)
plan = plan_streamed_tiles(selection)
run = replay_streamed_tiles(plan)
assert (plan.peak_upper, run.peak, run.traffic) == (15,15,448)
assert selection.lower_bound <= run.traffic <= plan.traffic_upper
```

The same API accepts the declaration from a new binary einsum path.
Each tile reports both free and contiguous reduction sides;
`plan.intermediate_blocks` describes full and resident intermediate
shapes and scalar word counts.
See [streamed tiles](papers/notes/streamed-tiles.md) for exact counts,
matching lower/upper leading terms in specified growth regimes, and
limits: materialized stages, no fusion, general ordered-domain or
in-place schedules yet, no general optimality claim. The SYRK
[affine-line witness](papers/notes/shared-factor-gap.md) is a separate
full scaled ordered-control schedule, including scalar memory costs. The separate [Cholesky panel-pair witness](papers/notes/cholesky-panel-pairs.md)
preserves the complete ordered factorization and attains its weaker
native coefficient along a growing family. These are research witnesses,
not outputs of the general planner.


## Derive extent-aware bounds

The unrestricted GEMM equality box has sides square root of S. For a
short reduction axis this box cannot fit within the program domain.
Add singleton-coordinate projections to the cover, not phantom memory
charges. The solver derives an exact family of caps and their regimes.

```python
from deinsum import analyze_extents, gemm

envelope = analyze_extents(gemm(100, 100, 4))
assert envelope.report.extent_violations(324) == ("k",)
assert str(envelope.report.intensity) == "1/2*S^(1/2)"
thin, = envelope.active_intensities(324)
assert str(thin.intensity) == "k"
assert envelope.cap_at(100) == 192
assert envelope.finite_bound(324).value == 10800
```

The symbolic branches, their exact inequalities and crossovers remain
available even when one branch is not active at the declared shape. The
linear branch has a limiting intensity, not an attaining infinite tile.
The finite count uses the best member's integer phase bound and compulsory
floor; the full-domain volume also caps every phase. This optimizes the
enumerated certificate family, **not** the nonlinear clipped-box KKT
problem or a legal schedule. See the [derivation](papers/notes/extent-envelope.md).

### Declare both Jacobi sweeps

```python
from deinsum import (jacobi1d, translated_inputs, sweep_memory,
                     analyze_space_time, replay_sweeps, trace_sweeps)

p = jacobi1d(5, 2)
assert p.sweep_count == 4
assert str(p.symbolic_work()) == "2*M*T"  # M = N-2
projection, = translated_inputs(p.period[0], "B")
assert projection.minimum(3) == 5
profile = sweep_memory(p)
assert profile.specialize() == (7, 3, 10)  # reads, writes, retained words
assert replay_sweeps(p, None, 10, trace_sweeps(p, 10)).traffic == 10
proof = analyze_space_time(jacobi1d(102, 100))
assert str(proof.term) == "(2*M*T)*S^(-1)"
assert proof.finite_bound(10).count.value == 1330
```

The fixed boundary words retain their physical identity across time.
The interval ledger derives compulsory traffic 2N and sufficient retained
capacity 2N in symbolic form, independently of T. The [space-time proof](papers/notes/jacobi-space-time.md)
derives the leading term via incoming versions and excludes an exact
boundary strip from the finite phase count. Strict physical-buffer
replay checks interleavings across sweeps; an optimal temporal tiling
and recomputation replay are not claimed.

## Use your own declaration

Order the axes of an `Access` by tensor dimension. A positional `Statement` adds the product of its two inputs to the output, in the stated reduction order. A fresh scalar has shape `()` and starts at zero for free.

```python
from deinsum import Access, Program, Statement, replay, trace_in_statement_order

dot = Statement(Access("left", "r"), Access("right", "r"), Access("answer", ""), "r")
program = Program({"r": 2}, [dot], outputs=("answer",))
trace = trace_in_statement_order(program)
run = replay(program, {"left": [2, -3], "right": [4, 5]}, capacity=3, trace=trace)
assert run.outputs == {"answer": -7}
assert (run.reads, run.writes, run.peak) == (4, 1, 3)
```

Keyword statements take `output=`, `operands=`, `reduction=` and an optional pure `function`. Without a function the previous value is implicit. With a function, include the output access in the operands to read its previous version. Otherwise the function assigns a new value. Numerical replay evaluates the function, while I/O analysis uses the accesses alone.

### Replay LU and a time stencil

The LU update reads two earlier values of the matrix it writes. The stencil reads three shifted values at time `t` and writes at `t+1`. Both update input arrays in place. These small examples use count-only replay with `inputs=None`.

```python
from fractions import Fraction
from deinsum import Access, Program, Statement, replay, trace_in_statement_order

a = Access("A", "ij")
update = Statement(
    output=a, operands=(a, Access("A", "ik"), Access("A", "kj")),
    reduction="k", function=lambda old, x, y: old - x * y,
    order="kij", bounds={"i": ("k+1", "I"), "j": ("k+1", "J")},
)
matrix = Program({"i": 5, "j": 5, "k": 5}, [update], outputs=("A",), in_place=("A",))

step = Statement(
    output=Access("A", "it", offsets=(0, 1)),
    operands=(Access("A", "it", offsets=(-1, 0)), Access("A", "it"),
              Access("A", "it", offsets=(1, 0)), Access("B", "i")),
    reduction="", function=lambda x, y, z, b: Fraction(x + y + z, 3) + b,
    order="ti", bounds={"t": (1, "T"), "i": ("t", "I-t")},
)
stencil = Program({"i": 5, "t": 3}, [step], outputs=("A",),
                  in_place=("A",), shapes={"A": (5, 4)})

for program, capacity, expected in [(matrix, 17, (30, 24, 16)), (stencil, 8, (4, 8, 4))]:
    run = replay(program, None, capacity, trace_in_statement_order(program))
    assert (run.updates, run.reads, run.writes) == expected
    assert run.peak == capacity
    assert run.traffic == program.compulsory
```

Bounds are half-open, clipped to the declared extents. Lowercase names refer to enclosing loop axes and uppercase names to extents. Here `A` needs `T+1` columns because the stencil writes one step ahead. Specify `shapes` for arrays with offsets. An access selects one loop coordinate per dimension plus a constant.

A kernel read as a tensor in SOAP Example 6 uses an index such as `i+a`, with both axes varying. This access cannot be declared yet. The [§5.3 rule](papers/notes/soap-restatement.md) uses a projection that bounds the overlap for a non-injective access.

Construction rejects out-of-range accesses, bounds on the current or an inner axis, reductions that overwrite without reading their result, and fresh arrays with unwritten addresses. A read through another access of the same statement is refused if some address is read before its first update and written later. An in-place address that is never written keeps its input value.

### Inspect a program

| Question | Queries |
|---|---|
| Which iterations execute? | `loop_order(name)`, `points(name)`, `in_domain(point)`, `work_of(name)` |
| Which version supplies a read? | `words(point)`, `sources(point)`, `same_statement_reads(name)`, `producer(word, step)` |
| What happens to one address? | `chain_axes(name)`, `chain_length(word)`, `uses_of(word)`, `readers_of(word)` |
| How much data is touched? | `image_size(name, access)` gives a count and its formula status. `enumerated_images` identifies accesses counted by visiting addresses for the floor. |
| What must be transferred? | `compulsory` counts input addresses read at version zero and written final addresses. Intermediates incur no compulsory transfer. `total_words` is a sufficient capacity for retaining all logical words. |

`program.updates_in_place(name)` identifies input arrays updated by the program. Inspect `program.intermediates` for the tensors that may be recomputed and `program.update_with_most_words(name)` for a simultaneous storage requirement. For example, retaining the intermediate of `two_mm(2, 3, 5, 7)` in statement order moves 70 words at peak 42. Passing `release=True` to `trace_in_statement_order` moves 90 at peak 37.

### More declarations

For the controls in [Table 2](#soap-table-2), use `gemm`, `two_mm`, `polybench_three_mm`, `three_mm`, `syrk`, `triangular_syrk`, `symm`, `trmm`, `lu` or `cholesky`. All constructors return a `Program`. The [controls](src/deinsum/kernels/controls.py) document shapes, omitted operations and access maps.

| Control | Extents | Purpose |
|---|---|---|
| `fusion` | `i, j, k` | Store an intermediate or consume it immediately. |
| `mttkrp` | `i, j, k, l` | Store, tile or recompute the Khatri–Rao product. |
| `deinsum_chain` | `i, j, k, a, l` | Deinsum §II, `ja,ka->jka`, then `ijk,jka->ia`, then `ia,al->il`. |
| `ri_tk` | `i, m, s, p` | `is,msp->imp`, then `imp,inp->mn`. Both operands read the same intermediate, with `n=m`. |
| `right_looking_cholesky` | `n` | A different triangular update with `k < j ≤ i`. |
| `symmetrized_product` | `n` | A five-operand statement updating `C` with `AB + BA`. |
| `example_one` | `n, t` | SOAP Example 1, a stencil with a shrinking domain. |
| `st1` | `n, m` | Figure 2's first statement with offset reads. |
| `fixed_tap_filter`, `three_tap_filter` | `n` | Offset reads with two or three taps. |
| `triangular_sum`, `short_inner` | `n` | A diagonal and empty inner loops. |
| `uneven_split` | `n, w` | A bound clipped at the extent. |

## Analyze a declaration

The same declaration supplies the access-annotated symbolic dependence graph, tensor extents, ordered reductions and final outputs. For example, compute `h = A v`, then `score = h · w`:

```python
from deinsum import Access, Program, Statement, analyze_io, replay

program = Program(
    {"i": 2, "k": 3},
    [
        Statement(Access("A", "ik"), Access("v", "k"), Access("h", "i"), reduction="k"),
        Statement(Access("h", "i"), Access("w", "i"), Access("score", ""), reduction="i"),
    ],
    outputs=("score",),
)

capacity = 5
rule = {"h": True}  # only this intermediate may be recomputed
report = analyze_io(program, capacity=capacity, recomputation=rule)
for group in report.groups:
    print(group.statements, group.tile)

chosen = report.candidate()  # a Candidate, a NoFit or an Infeasible
assert chosen.order.label == "h in boxes of i by 2"  # the statement orders' 16 transfers in four words

data = {"A": [[1, 2, 3], [4, 0, 1]], "v": [2, -1, 1], "w": [-1, 2]}
run = replay(program, data, capacity=capacity, trace=report.candidate_trace(), recomputation=report.recomputation)
assert run.outputs == {"score": 15}
assert run.peak == chosen.counted.peak == 4
assert 12 <= report.lower_bound <= run.traffic  # 11 input reads and one final store are compulsory
assert run.traffic == chosen.counted.traffic == 16
```

`report.recomputation` snapshots the same rule `replay` accepts. Here the floor of 12 wins: neither statement nor their group gives a stronger count valid for every permitted trace. The selected order costs 16. The gap says nothing about whether a different legal order could do better.

### Reading the certificate

Use **`report.bounds.lower_bound`** for a reproducible comparison of finite proofs. `report.bounds` takes the maximum of the compulsory floor and applicable counts. Each connected group sums member work caps at a common budget, giving each member the entire budget. The report takes the maximum across groups because a transfer can serve several of them.

**`report.lower_bound` follows `report.certificate` and can decrease.** If a required update cannot fit, the report claims the floor immediately. If `candidate()` exhausts all strategies and returns `NoFit`, it claims the floor from then on and records the least-peak miss in `certificate.no_trace`. A single strategy's failure is insufficient. The [regression case](tests/test_analyze.py) at `S=3` changes from 186 to 111 while `bounds.lower_bound` stays 186. A family miss leaves open the possibility of another legal schedule.

`recomputation=True` permits repeated intermediate passes, `False` computes each point once and a mapping grants permission selectively. Final outputs are computed once. All three settings preserve the declared reduction order.

Read `Group.explanation` under the report's rule. For each count it compares the raw `term` with the compulsory floor. `value` is the larger of the two, within that count's scope. `certificate.explanation` names the selected bound and the rule it covers. For example, at `3⁴, S=8` MTTKRP's conditional term is 60, but the strongest term covering every trace under the default rule is 28. The report claims the floor of 54.

For a final output reading a direct input and a reduction-free product of two inputs, `mixed` counts local and incoming products separately. Each class gets the whole projection budget. `phase_local` requires **every** consumed product to be made in its consumer's counting phase at that specific budget. The report never promotes that condition to an unconditional claim. `GroupCertificate.claim` filters by the names permitted to repeat.

At `8⁴, S=8` the MTTKRP mixed proof gives 1,551 transfers; making each `x` once gives 2,498. The continuous fused `soap_reference` gives 3,072. Its `required_data` lists each operand and result of a single statement or each distinct external access of a fused group. `recorded_data` follows the pinned simplification, and `beyond` names what the pass may state where the declaration cannot settle it. Two reads of the same tensor can contribute two terms to `required_data` while the proof charges the union of their addresses once. A certified exponent need not give an attaining tile: `inner_tile` can be `None`. See the [upstream comparison](repro/upstream-soap/test_reference.py).

### Candidate orders

`reuse` runs under the strict rule; its hypotheses name the relevant intermediates made once. When repeats are permitted, `recompute` runs under the report's rule. The order of `candidate_orders` breaks ties:

1. Try statement order with release between statements, then retention. Requesting `report.fallback` counts just the first order.
2. Visit reducing statements with free axes in declaration order. On each free axis try sides 1 through 4 and the reference side and its two neighbours, in range and sorted. A reference side is the floor of the upper endpoint of its enclosure, clipped to `[1, extent]`. Clip the last box at each edge. Stored boxes use the member's reference. For each shape, try the producer whole and in lines along each free axis if it has several. Try locally supplying each intermediate read only by this statement, adding sides near the pair's fused tile. `box_spans` offers one-step retention or first-to-last touch where applicable.
3. A pair's `Group.tile` can also cut a reduction into consecutive blocks. Rank only reduction axes by the upper endpoints of their side enclosures at the requested capacity, before clipping and with ties in declared order. The largest streams in the SOAP reference. For execution, clip the second side and try it if it gives a partial block wider than one. A full side still gives one block per outer index tuple: with reduction `jk`, all of `k` in each `j` is `j` by one. Skip this alternative if it gives only one block. Offer a distinct partition once without span variants, alongside the uncut boxes. Make each supplied word once per block before its first read in either operand. `makes_once` checks every split axis against every supply read. See [streaming dimension](GLOSSARY.md#boxes-slabs-and-recomputing) for how the pinned estimator differs.
4. For each connected group of several statements that all reduce and have free axes, try all combinations of plain member boxes (`BoxSequence`). Nonmembers run whole in their declared positions.

`candidate()` ranks fitting orders by transfers, peak, executed updates, then family order. `candidate_trace()` makes a fresh trace or raises `ValueError` naming the failure. `NoFit` lists each order's `Miss` with peak evidence only. `Infeasible` exhibits an update whose distinct words cannot coexist. The family has limits: for MTTKRP at `2⁴`, under either rule, it moves 24 words at capacity ten against an independent optimum of 21. At eleven both costs are 20.

## Validation tiers

`python -m tests.run fast` omits only explicitly marked expensive
search/integration checks. `python -m tests.run extended` runs those
checks; `python -m tests.run full` or normal unittest discovery runs
everything. The [validation review](papers/notes/architecture-validation.md)
explains the distinction. Run full checks before releasing or changing
schedule search/selection; measure domain performance separately.

## Roadmap

1. **Target representative A3 source cases.** The 3MM graphs and independent ledger are corrected. Use Jacobi-1D, triangular SYRK, LU and Cholesky to close gaps in the model; defer the full source census.
2. **Extend one-statement formulas (A4–A5).** Extent-aware caps and exact regime selection now exist for supported fresh statements. The Jacobi space-time proof and strict repeated-sweep replay are implemented. LU and weaker Cholesky/SYRK projection certificates and a pair-affine primitive are implemented. Extend the affine representation and close the coefficient gaps; keep scope explicit.
3. **Analyze programs (A6–A9).** A shared selector, explicit einsum path frontend, multiwriter and vertex-repeat contracts, and per-stage seeds are implemented. Extend half-covered forests to more general group supply, multiwriter/vertex supply, affine projection integration and the 2020 LU reuse proof. Validate against the paper and pin separately; defer RI-TK until the representative SOAP scenarios are covered.
4. **Move to Deinsum (B1–B3).** Replay legal tiles, model grid ownership, reductions and redistribution, then check virtual ranks before measuring MPI. Use the §II chain and MTTKRP before the [RI benchmark](benchmarks/ri/README.md).

The [review](papers/notes/soap-table2.md#proposed-work-and-acceptance-checks) gives the proposed order and acceptance checks. The [engine plan](.scratch/plans/soap-engine.md) tracks the stages and the [longer roadmap](.scratch/plans/09-20.md) covers later work.

<details>
<summary>Operations and proof objects</summary>

| Operation | Question answered | Scope |
|---|---|---|
| `replay` | Is this trace legal under a recomputation rule, and what does it transfer and execute? | Checks one explicit trace. `True` (the default) lets intermediates be discarded and made again, `False` computes every point once, and a mapping permits only the intermediates it maps to `True`. Final outputs are always computed once. Returns outputs, reads, writes, peak and executed updates. Pass `None` for the inputs to check legality and count without values; `outputs` is then `None`. `resident_at_peak` and `peak_at` name the words resident when the peak was first reached and the operation that reached them. |
| `three_projection_bound` | Do the two operands and the result of a chosen statement cover each index at least twice? | If so, and the tensors are distinct, their three projections give a phase bound at a stated budget, `3S` by default. It counts every creation of an intermediate among them, so it covers every trace under `False` and, under permission, only the traces that make that intermediate once. This checks one proof; [the upstream SOAP milestone](.scratch/specs/06-upstream-soap.md) addresses selection of projections and statement groups. |
| `WorkCap`, `uncovered_axes` | How much work can a tile do on a budget of `X` words? | A **cover** weights the projections of a domain so that every axis carries total weight at least one. Its cap `∏(w·X/α)^w` is floored in exact integer arithmetic, and `αS/(α−1)` is the budget of least intensity. In floating point the fused MTTKRP cap floors to 15 at `X=20`; exactly, it is 16. |
| `optimal_cover`, `cover_family`, `Cover.certify`, `tensor_weights`, `tile_constants`, `cover_proposer`, `VertexProposer`, `HighsProposer` | Which cover bounds a statement's work, and who proposed it? | The incidence of the statement's accesses goes to a **cover proposer**: the default enumerates the vertices of the cover problem and its dual exactly, and an adapter to SciPy's HiGHS sits behind the optional extra `solver` (`python -m pip install -e '.[solver]'`). The package admits a pair of weights and tile lengths only through the exact check `Eᵀw ≥ h`, `Ee ≤ 1`, `Σw = hᵀe` in rationals, refuses a pair that fails and never repairs it; the certificate names the proposer. Weights are summed by tensor over the union of its charged addresses, so the matrix square's three half weights become `(1, 1/2)` on `(A, C)`. The exponent is not the constant: among covers of one weight the most spread is tightest, `X²/16` against `X²/4` on the four-term control. `cover_family` adds the equal half weights when they cover, since at a small budget a looser cover can give the smaller work cap. |
| `analyze_symbolic` | What exact symbolic term follows from the declaration? | Returns work polynomials, access images for unshifted rectangles, cover, grouped charges, continuous cap/intensity and a finite certificate under explicit scope. Unsupported domains and joint/version accounting carry reasons. |
| `phase_bound`, `phase_bounds`, `cover_counts`, `group_counts` | Which counts apply at this capacity? | `PhaseBound.scope` states the premises. Unless given `X`, the search maximizes `term` before applying the compulsory floor to obtain `value`. `stop` identifies the stopping proof: work fits, a falling envelope, a linear closed form or a walk of step endpoints. Each `classes` entry lists access weights, their sums by tensor and the cap floor at `X`; `last_phase` is the work left after filling the counted full phases. [Proof and reproducible tables](papers/notes/certified-covers.pdf). |
| `phase_local_holds` | Does this trace meet the premise of the conditional bound at this budget? | Cuts the trace by the same marks and reports whether every consumed product was made in its consumer's phase; it refuses a statement that has no conditional count. It reads moves and updates; only `replay` checks that the trace is legal. |
| `trace_in_statement_order`, `emit_moves_for_grouped_updates` | Which memory moves implement this order? | Constructs a witness to try; `schedule_in_statement_order` remains an alias of the first until the milestone's review, under its former flag `release_between_statements`. The emitter takes a complete legal order split into **groups**: a word stays resident from its first to its last touch in its group, narrowed by `hold`, a **span** of axes per tensor. At a split, the `recomputation` rule decides whether an intermediate that a later group only defines again is stored. Pass the trace to `replay` to check dependencies, numerical outputs, capacity and traffic. |
| `box_updates` | Which updates of one statement lie in a clipped box of its free axes? | An order, visited reduction step by reduction step in the declared order, so every output word gets its steps in order wherever the box lies. It emits no moves: give it to the emitter as one group. |
| `replay_candidates` | What does each named candidate cost at one capacity? | Replays every candidate at that capacity and reports `None` for one that does not fit, never the cost it would have at a larger capacity. With `None` for the inputs both comparators count without values. |
| `candidate_orders`, `StatementOrder`, `BoxOrder`, `BoxSequence`, `box_sides`, `box_spans`, `box_supplies`, `makes_once` | Which orders does a strategy try? | Statement order with release, then retention, then clipped boxes with stored or locally supplied operands, then sequences boxing several statements. A repeated supply requires that particular intermediate's permission. Each `trace(program)` gives a fresh trace. [Family and tie order](#candidate-orders). |
| `symbolic_graph`, `SymbolicGraph` | Which tensor does each statement read through which access? | The dependence edges of a declaration, access by access, with tensors as vertices and one self-edge per accumulator. `consumers` lists the statements that read a tensor as an operand. |
| `recompute_x_in_box`, `store_x_then_tile_u`, `recompute_h_in_place`, `recompute_h_after_split`, `candidate_schedules` | What do the hand schedules of the published declarations cost? | Orders written for the declaration that `mttkrp` or `fusion` builds, and rejected on any other. A box narrower than all rows makes `x` again: the default rule or one permitting `x` accepts it, `False` does not. Of fusion's schedules, one repeats the steps of a single `h` with its operands resident, and the other makes every `h` again just before its consumer after a split, which costs more than storing it. `store_x_then_tile_u` is the family's `BoxOrder("u", {"i": rows, "l": columns}, lines={"x": "j"})`, its stored box with `x` made in lines, trace for trace. `candidate_schedules` names the family that `python -m deinsum mttkrp` compares, each as `((kind, label), trace)` with kind `reuse` or `recompute`, the strategy that decides the rule the trace needs. It is what was tried, not an optimum. |
| `best_feasible_candidate_by_replay` | Which supplied feasible candidate moves the fewest words under a recomputation rule? | Finite family only. Both comparators snapshot the rule before reading any candidate. The order is `Replay.cost`: lower traffic, then lower peak, then fewer updates, then the first supplied candidate. |
| `least_cost` | Which measured candidate wins? | The one ranking the comparators and a report share: `Replay.cost`, then supplied order. Give it `(label, replay)` pairs. |
| `analyze_io`, `Report` | What is proved and what fits? | `bounds` preserves the finite counts. `certificate` and `lower_bound` fall back to the floor on proven infeasibility or after `candidate()` exhausts the family without a fit. `soap_reference` gives comparisons by group. [Worked example](#analyze-a-declaration). |
| `min_capacity_at_compulsory_traffic` | What is the smallest capacity permitting just the required reads and final stores? | Exact for tiny instances under `False`, where every point runs once: caches equivalent completed-update sets and returns a witness. The threshold is the same under the default rule when `each_intermediate_feeds_one_consumer` holds: each intermediate word feeds at most one distinct update, even if it fills both operand slots. At compulsory traffic the pass supplying that update suffices. Where several updates read a word, recomputation can lower the threshold. A least traffic at another capacity need not carry over. |
| `peak_histogram` | How many complete orders have each first-to-last-use peak? | Explicit tiny enumeration of compute-once orders, for comparison; impractical even for the MTTKRP example. |

See the [MTTKRP walkthrough](.scratch/specs/04-mttkrp.md#reproduce-and-adapt) for a custom declaration and candidate comparison.

</details>

<details>
<summary>Earlier milestones</summary>

| Milestone | Work in order |
|---|---|
| [06 — Reproduce upstream SOAP](.scratch/specs/06-upstream-soap.md) | Closed with [verified remote records](.scratch/tickets/06-upstream-soap/04-close-remote-evidence.md) for GEMM, fusion and MTTKRP. |
| [07 — Selective recomputation](.scratch/specs/07-recomputation.md) | Closed with replayed witnesses for [product projections](.scratch/tickets/07-recomputation/04-product-projections.md), [protected operand uses](.scratch/tickets/07-recomputation/05-operand-uses.md) and [rule snapshots](.scratch/tickets/07-recomputation/06-rule-snapshot.md). |
| [08 — Implement `analyze_io`](.scratch/specs/08-analyze-io.md) | Closed with [shared-product proofs, ordered boxes and replay comparisons](.scratch/tickets/08-analyze-io/04-shared-products.md#verification). Reproduce [note 5](papers/notes/certified-covers.pdf) with `python papers/notes/strongest_budget.py --all`. |
| [09 — Analysis and dense RI](.scratch/specs/09-analysis-and-ri.md) | Corrected the [streaming axis](.scratch/tickets/09-analysis-and-ri/01-streaming-axis.md#verification) and [proof records](.scratch/tickets/09-analysis-and-ri/02-proof-controls.md), then [froze the sequential controls](.scratch/tickets/09-analysis-and-ri/03-baseline.md). `python papers/notes/sequential_controls.py` derives them again and names any quantity that moved, then [shared the RI cases](.scratch/tickets/09-analysis-and-ri/04-benchmark.md#second-review) and [checked the dense reference](.scratch/tickets/09-analysis-and-ri/05-reference.md#expected-outputs). The RI sequences are [parked](.scratch/plans/soap-engine.md#parked). The [six upstream records](repro/upstream-soap/observed/) include 2MM, the §II chain and RI-TK. |

</details>

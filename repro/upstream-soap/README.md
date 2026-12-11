# Reproducing the pinned upstream SOAP analysis

This is the reproduction that [spec 06](../../.scratch/specs/06-upstream-soap.md) asks for before
any optimizer is generalized. The pinned DaCe revision builds its statement graph for each of our
three programs, compares statement groups, and asks a solver for each group's intensity and tile.
Everything it computes along the way is written to `observed/`; a failure records its stage.

It is kept apart from the installed package: the package needs only the standard library, and this
needs a 2022 DaCe, which does not import on current Python.

## What is pinned

| | |
|---|---|
| DaCe commit | `7688e07e522aaeeae91d216bd856d3fcfa2b9a97` (10 Nov 2022), the tip of `soap-merge-master`, in no release tag |
| Python | 3.10; the pinned code declares `>=3.6,<3.11` |
| SymPy | 1.9; the pinned code imports `sympy.core.compatibility`, removed later |
| NetworkX, NumPy | 2.8 and 1.23 |
| opt_einsum | `>=3.3.0`, the minimum upstream declares; its version is in every record |

The commit is read from [`PIN`](PIN) and fetched by full SHA from `https://github.com/spcl/dace.git`.
The submodules are not fetched: they are not needed to import DaCe or to analyze SDFGs.

## Run it on a remote server

From a clean clone, in a shell where `conda` is initialized:

```sh
./bootstrap.sh     # once: create the environment and fetch the pinned source under build/
./run.sh           # all three examples, one process each; records land in observed/
```

`run.sh` passes its arguments on, for example `./run.sh --example gemm`.

To check the parts that need no DaCe, run the unit tests inside the environment:

```sh
conda run -n deinsum-upstream-soap python -m unittest discover -s . -t . -p 'test_*.py'
```

Then commit `observed/` (the JSON records, the logs and `summary.md`) or send that directory back.
`build/` holds the fetched source and upstream's scratch files; it is ignored by git.

## The solver is a seam

Upstream's `SoapStatement.solve` hands one request, `"<Dom_size>;<H_size>"`, to whatever object has a
`send_command` method. Upstream's own solver is a MATLAB server with the Symbolic Math Toolbox.

| `--solver` | What answers | Labelled in the record as |
|---|---|---|
| `open` (default) | [`open_solver.py`](open_solver.py): a closed form derived here and checked against a numerical solve of the same optimization | an open-solver response, not an upstream observation |
| `cache=PATH` | upstream's own `Solver`, reading replies from a cache of MATLAB answers | upstream's solver, from cache |
| `upstream` | upstream's own `Solver` as DaCe's configuration or `DACE_SOAP_*` environment variables say | upstream's solver |

A request the open solver cannot close exactly is rejected, never guessed, and the record names it.
Upstream's own solver needs care: with reply caching on, which is DaCe's default, it measures the
cache file before anything else, so `--solver upstream` is refused until `soap.solver.db_path` names
an existing cache. Outside cache-only mode it waits for a MATLAB server, so each example is stopped
after half an hour and its log says so.

The open solver reads the request as the optimization upstream poses: maximize the work `H` over
tile lengths of at least one subject to the required data `Dom` not exceeding the budget `X`. A
fractional cover of the variables by the monomials of `Dom` gives the exponent of the work bound,
the tile follows from making every monomial take its weighted share, and the best budget is where
the intensity `H / (X - S)` is least. Each answer is compared with a numerical solve at three budgets.

## How the input is built

`sdfg_gen`, upstream's own generator, takes an einsum string and sample arrays, and lets opt_einsum
choose the contraction path. opt_einsum charges a contraction the product of the extents of all its
indices, doubles that when an index is summed, and keeps the first path of least total charge.

Our sequential programs fix a path, so the sample extents steer that choice, and the record shows
every attempt:

| Example | einsum | Path of our program | When opt_einsum picks it |
|---|---|---|---|
| GEMM | `ik,kj->ij` | the one contraction | always |
| fusion | `ijk,k,j->i` | `T` with `v`, then `h` with `w` | once `k > 2*i` and `j < k`; at equal extents the outer product `v*w` first charges less |
| MTTKRP | `ijk,jl,kl->il` | `v` with `w`, then `t` with `x` | always: `v` with `w` sums no index, so it is not doubled |

The first fusion attempt keeps equal extents on purpose: it records the different program upstream
builds there. The path is compared as contractions, not as strings, because opt_einsum lists the
operand at the higher position first and upstream then swaps the operands of its matrix-product-like
contractions.

## What is recorded

For each example, `observed/<example>.json` holds the environment, the path attempts, upstream's
statement graph before and after it compares groups, and one entry per `SoapStatement.solve` call in
call order: the group, its accesses, `Dom_size`, `H_size`, `V`, the branch taken, the solver exchange,
`rhoOpts`, `Q` and the tiles. Then come the integer local domain and process grid upstream derives at
eight words, and the open solver's numerical checks. `observed/summary.md` summarizes the three.

Branches are named as upstream's `solve` names them by its code: `no_free_symbols`,
`constant_intensity`, `free_parameter`, or `solver`. `H_size` is kept as computed before the call:
upstream overwrites it on the solver path.

## Read the records with care

- An open-solver response is a labelled reference. Spec 06 counts only upstream's own solver as an
  observation of that step.
- Upstream's integer local domain floors its *outer* tile, the tile as if the whole budget were fast
  memory. Its *inner* tile is the tile at the best budget. Both are recorded at eight words, where
  they differ: for GEMM, 1 against 2.83.
- The decomposition runs with `chosen_par_setup` set to `memory_independent`, as upstream's own
  `deinsum` entry point does. Its failure at eight words, if it fails, is itself a recorded fact.
- [`test_capture.py`](test_capture.py) checks this plumbing against a stand-in that speaks the same
  protocol. The stand-in is not upstream; the pinned run is the evidence.

# Reproducing the pinned upstream SOAP analysis

This is the reproduction that [spec 06](../../.scratch/specs/06-upstream-soap.md) asks for before
any optimizer is generalized. The pinned DaCe revision builds its statement graph for each of our
three programs, compares statement groups, and asks a solver for each group's intensity and tile.
Everything it computes along the way is written to `observed/`; a failure records its stage.

It is kept apart from the installed package: the package needs only the standard library to install and run, and this
needs a 2022 DaCe, which does not import on current Python. The package's optional `solver` extra, an adapter to SciPy's
HiGHS [decided for 08/02](../../.scratch/tickets/08-analyze-io/02-projections-and-tile.md), is not part of this
environment file; this environment has SciPy for its own numerical checks, so the adapter's tests, once they
exist, run with this environment's interpreter from the repository root, with `PYTHONPATH=src`.

## What is pinned

| | |
|---|---|
| DaCe commit | `7688e07e522aaeeae91d216bd856d3fcfa2b9a97` (10 Nov 2022), the tip of `soap-merge-master`, in no release tag |
| Python | 3.10; the pinned code declares `>=3.6,<3.11` |
| SymPy | 1.9; the pinned code imports `sympy.core.compatibility`, removed later |
| NetworkX, NumPy | 2.8 and 1.23 |
| opt_einsum | `>=3.3.0`, the minimum upstream declares; its version is in every record |
| Git | 2.56 from conda-forge, so that bootstrapping and capturing both work on a host without Git of its own |

The commit is read from [`PIN`](PIN) and fetched by full SHA from `https://github.com/spcl/dace.git`.
The submodules are not fetched: they are not needed to import DaCe or to analyze SDFGs.

Git is in the environment so that a host without Git of its own can still run `bootstrap.sh`,
which fetches the pinned source, and capture, which attests both checkouts. Should it ever be in
the way, `conda remove -n deinsum-upstream-soap git` takes it out again together with the nineteen
packages only it needed: twenty in all, none of the other pinned packages, as a dry run shows.
Then delete its line from [`environment.yml`](environment.yml). Both then use a Git on the host,
should there be one; a capture without one leaves its records incomplete.

## Run it on a remote server

From the repository root on a POSIX server where `conda` is initialized, start with GEMM:

```sh
cd repro/upstream-soap
./bootstrap.sh
conda run -n deinsum-upstream-soap python -m unittest discover -s . -t . -p 'test_*.py'
./run.sh --example gemm --solver open --out observed/gemm-open
```

Inspect `gemm.json`, `gemm.log` and `summary.md` there. Check `ok`, the path match, selected groups,
recorded requests, solver identity and replies. With a genuine MATLAB reply cache, repeat into a
different directory (the supplied cache is read-only):

```sh
./run.sh --example gemm --solver cache=/path/to/matlab-replies.json --out observed/gemm-cache
```

Then run `fusion` and `mttkrp` with their own `--out` directories, or omit `--example` to run all
three in one invocation. Keep the JSON, logs and summary under `observed/` and commit them once
checked. `build/` holds the fetched source; each worker gets a private temporary directory for
upstream's scratch files. A retry replaces only the requested records and summarizes only that
invocation, including timeouts.

A record is `complete` only if the analysis finished **and** what it ran from is attested: the
commit of this repository, with no modified or staged file and no untracked file Git does not
ignore outside the output directory, and `build/dace` at the commit in `PIN`, likewise unmodified.
Commit the harness before capturing. Any difference is listed in the record and the summary, and
the exit status is non-zero; a record from a tree that is not clean is not evidence. Capturing the
examples separately into tracked directories therefore settles each capture's records before the
next, by committing them or setting them aside with `git stash`: the next capture would otherwise
see them as modifications. Captured that way, the three records below attest one harness commit,
which [`test_records.py`](test_records.py) names.

## The solver is a seam

Upstream's `SoapStatement.solve` hands one request, `"<Dom_size>;<H_size>"`, to whatever object has a
`send_command` method. Upstream's own solver is a MATLAB server with the Symbolic Math Toolbox.

| `--solver` | What answers | `responder` of every exchange |
|---|---|---|
| `open` (default) | [`open_solver.py`](open_solver.py): a closed form derived here and checked against a numerical solve of the same optimization | `open-solver`: a labelled reference, not an upstream observation |
| `cache=PATH` | upstream's own `Solver`, reading replies from a cache of MATLAB answers | `upstream-solver-cache`: upstream's solver, from cache |
| `upstream` | upstream's own `Solver` using DaCe's configuration | `upstream-solver`: upstream's solver |

A request the open solver cannot close exactly, or whose numerical check fails or cannot be run,
is rejected before any reply is sent. Cache paths are resolved relative to the invoking shell;
upstream reads a private copy because its shutdown normally rewrites the cache file.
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
builds there. If all attempts miss the requested path, capture records the attempts and stops before
analyzing a different program. The path is compared as contractions, not as strings, because opt_einsum lists the
operand at the higher position first and upstream then swaps the operands of its matrix-product-like
contractions.

## What is recorded

For each example, `observed/<example>.json` holds what the capture ran from, then the environment,
the path attempts, upstream's statement graph before and after it compares groups, and one entry
per `SoapStatement.solve` call in call order: the group, its accesses, `Dom_size`, `H_size`, `V`,
the branch taken, the solver exchange, `rhoOpts`, `Q`, the variables received and the tiles. Then
come the integer local domain and process grid upstream derives at eight words, and the open
solver's numerical checks. The summary in the chosen output directory covers the requested
examples only.

What it ran from is asked of Git at capture time, since neither `PIN` nor the import path says
what `build/dace` holds ([`provenance.py`](provenance.py)):

- `provenance.harness`: the commit of this repository, the tracked files that differ from it and
  the files Git does not track there, with paths relative to the repository root;
- `provenance.upstream`: the same for `build/dace`, which is a checkout of its own, plus whether
  its commit is the pin;
- `invocation`: the command line, the working directory, the interpreter and the hash seed, paths
  relative to the repository where they lie inside it;
- `environment`: the versions of Python and of every package the environment file names but `pip`
  itself; Git's version is under `provenance.git`.

Branches are named as upstream's `solve` names them by its code: `no_free_symbols`,
`constant_intensity`, `free_parameter`, or `solver`. `H_size` is kept as computed before the call:
upstream overwrites it on the solver path. Each exchange names its `responder` with the label the
table above gives, and `variables` lists what the reply assigned, in the reply's order; a direct
return has no reply, no variables and empty tile fields.

## Read the records with care

- An open-solver response is a labelled reference. Spec 06 counts only upstream's own solver as an
  observation of that step.
- The integer local domain is the work assigned to one process. In the
  [GEMM capture](observed/gemm-open/summary.md), with one process and eight fast
  words, it spans the entire `8 × 8 × 8` domain. The reported inner tile is
  `(sqrt(8), sqrt(8), streaming)`; it is not an executable integer tile at that capacity.
- The decomposition runs with `chosen_par_setup` set to `memory_independent`, as upstream's own
  `deinsum` entry point does. Its failure at eight words, if it fails, is itself a recorded fact.
- The proof of SOAP's Lemma 5 permits a vertex to be computed again inside a subcomputation, and
  the records do not say how often the product of the fused MTTKRP group is computed. Read as a
  sequential order on our path, which is an interpretation and not an observation, its recorded tile
  is tiled in `i` and would make `x` again in each row block; [research note
  4](../../papers/notes/recomputation.tex) replays that schedule.
- The committed records under `observed/{gemm,fusion,mttkrp}-open/` were captured on `host01`, each
  by `./run.sh --example NAME --solver open --out observed/NAME-open`; each names its day, its host
  and the harness commit it ran from. [`test_records.py`](test_records.py) holds them to the
  observations [spec 06](../../.scratch/specs/06-upstream-soap.md#findings-and-what-we-reuse)
  keeps and to that commit with a clean tree, and fails when a record attests nothing or
  disagrees; recapturing restates the commit there. Upstream iterates sets, and Python's
  per-process hash seed decides their order, so `run.sh` fixes that seed. Two captures of one
  commit then differ only in `started`, `finished` and the output directory. A capture into a
  directory inside the repository also lists its own staging directory in
  `provenance.harness.untracked`, under a name that is new each time. A capture started without
  `run.sh` names the seed it ran under, which may be none.
- [`test_capture.py`](test_capture.py) checks that agreement twice: against the stand-in, and, when
  `build/dace` is present, against the pinned upstream itself, each as two captures in separate
  processes under the fixed seed. It also checks this plumbing against a stand-in that speaks the
  same protocol, inside a throwaway Git repository so the attestation is exercised too, including
  the records a modified file or a wrong pin keeps incomplete. The stand-in is not upstream; the
  pinned run is the evidence.

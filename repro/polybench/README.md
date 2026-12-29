# PolyBench/C, pinned

The rows of SOAP's Table 2 are PolyBench kernels, and the paper names the
kernels and gives terms, not statements: each row's nest is read from
PolyBench's published source and recorded with its loops (spec 13, ticket 06).
This directory pins that source as [`../upstream-soap/`](../upstream-soap/README.md)
pins DaCe: the commit is in `PIN`, `bootstrap.sh` fetches it by that SHA into
`build/`, which the repository ignores, and `test_pin.py` checks a present
checkout against the pin. The package imports nothing from here.

**The source.** PolyBench/C 4.2.1 (beta), the 2016 release the paper cites
(its [28], the SourceForge project), as mirrored at
`https://github.com/MatthiasJReisinger/PolyBenchC-4.2.1`: one commit of
2016-06-10 holding eighty tracked files, the thirty kernels that
`utilities/benchmark_list` names, and `polybench.pdf`, its documentation.
`LICENSE.txt` is Ohio State University's software distribution license; the
source is cited, never redistributed from here. The author's page,
`cs.colostate.edu/~pouchet/software/polybench/`, offers only 3.2 (2012),
which differs: the `CHANGELOG` records that 4.1 removed two statements from
`cholesky` and that 4.2 fixed `syr2k`, which did twice the work. The pin's
own port (`dace/tests/polybench/`) agrees with this release on both kernels,
`cholesky.py` being the same dot-product form and `syr2k.py` looping `j ≤ i`;
the rows are read from the C source because the paper's nests are C loops.
The 4.2.1 `cholesky` is the dot-product form, four assignments in three
nested loops (two reductions, a division and a square root), with no column
update.

**Read on 2026-12-29 before pinning.** Every tracked file is text (C, Perl,
shell, plain) but the PDF; no tracked file is executable; the kernels call no
system, network or process function; the three Perl helpers under
`utilities/` that run commands are build tools this repository never runs.

**Bring it up.** `./bootstrap.sh` from this directory, then
`python -m unittest discover -s repro/polybench -p 'test_*.py'` from the
repository root with Python 3.10 or later; the test skips the checkout's
checks when `build/` is absent.

**Cite a nest** as its path at the pin, `linear-algebra/solvers/lu/lu.c` at
the commit in `PIN`, with the lines of its `#pragma scop` region.

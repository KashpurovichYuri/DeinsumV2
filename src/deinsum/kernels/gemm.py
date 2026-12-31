"""Declare classical GEMM and construct the output-tiled schedule of research note 1."""

from collections.abc import Iterator

from ..model import Access, Move, Point, Program, Statement


def gemm(rows: int, cols: int, depth: int, *, left: Access = Access("A", "ik"),
         right: Access = Access("B", "kj"), output: Access = Access("C", "ij")) -> Program:
    """Declare one ordered matrix product, SOAP's Table 2 row gemm by its leading-order statement, optionally permuting or renaming its tensors.

    PolyBench/C 4.2.1 at the pin, ``linear-algebra/blas/gemm/gemm.c``,
    ``#pragma scop`` lines 88–97: ``C[i][j] *= beta`` over ``j`` (lines 90–91),
    then ``C[i][j] += alpha * A[i][k] * B[k][j]`` nested ``for i, for k, for j``
    (lines 92–95). The row is the accumulation, ``C[i,j] += A[i,k]·B[k,j]``; the
    scaling by ``beta`` is of compulsory-traffic order and is omitted until
    several statements can write one array in statement order (the engine
    plan's A9), so the output is fresh and starts at zero where PolyBench's
    ``C`` is an input updated in place, and ``alpha`` is set to one. The control binds i, j, k, the reduction innermost;
    PolyBench nests ``k`` outside ``j``, and the bound, the exhaustive search
    and the tiler read no default loop order. SOAP's Table 2 gives the leading
    term as 2N²/√S as printed. The pinned DaCe fixture and the projection
    derivation give the cubic 2N³/√S at equal extents.

    >>> p = gemm(2, 3, 5, right=Access("T", "jk"))
    >>> p.tensors["T"].shape, p.work, p.compulsory
    ((3, 5), 30, 31)
    """
    statement = Statement(left, right, output, "k")
    _check_gemm(statement)
    return Program(dict(i=rows, j=cols, k=depth), [statement], outputs=(output.name,))


def _check_gemm(statement: Statement) -> None:
    """Check the access and reduction assumptions of the GEMM schedule: two unshifted operands accumulated in order."""
    maps = statement.accesses
    if (statement.reduction != "k" or len({a.name for a in maps}) != 3
            or any(sorted(a.axes) != sorted(axes) for a, axes in zip(maps, ("ik", "kj", "ij")))
            or statement.function is not None or any(a.has_offsets for a in maps)):
        raise ValueError("expected three distinct GEMM accesses on ik, kj, ij reduced over k, with no offsets and no function")


def tile_gemm_output(program: Program, width: int) -> Iterator[Move | Point]:
    """Keep one output tile across the reduction, clipping partial edge tiles.

    A full tile needs width**2 + 2*width words: output and both input segments.
    >>> from deinsum import replay
    >>> p = gemm(2, 2, 2)
    >>> inputs = {"A": [[1, 2], [3, 4]], "B": [[5, 6], [7, 8]]}
    >>> replay(p, inputs, 8, tile_gemm_output(p, 2)).traffic
    12
    """
    if type(width) is not int or width < 1:
        raise ValueError("tile width must be a positive integer")
    if len(program.statements) != 1:
        raise ValueError("expected a single GEMM statement")
    name, = program.statements
    _check_gemm(program.statements[name])
    m, n, depth = (program.extents[a] for a in "ijk")
    for i0 in range(0, m, width):
        rows = range(i0, min(i0 + width, m))
        for j0 in range(0, n, width):
            cols = range(j0, min(j0 + width, n))
            for k in range(depth):
                panel = [program.words(program.point(name, i=i, j=j0, k=k))[0] for i in rows]
                panel.extend(program.words(program.point(name, i=i0, j=j, k=k))[1] for j in cols)
                for word in panel:
                    yield Move("load", word)
                for i in rows:
                    for j in cols:
                        yield program.point(name, i=i, j=j, k=k)
                for word in panel:
                    yield Move("drop", word)
            for i in rows:
                for j in cols:
                    dest = program.words(program.point(name, i=i, j=j, k=0))[2]
                    yield Move("store", dest)
                    yield Move("drop", dest)


def demonstrate() -> None:
    """Print tiny exact evidence and compare the eight-by-eight bound with a replay."""
    from ..bounds import phase_bounds, three_projection_bound
    from ..exact import min_capacity_at_compulsory_traffic, peak_histogram
    from ..replay import replay
    from ..schedules import emit_moves_for_grouped_updates

    tiny = gemm(2, 2, 2)
    threshold = min_capacity_at_compulsory_traffic(tiny)
    inputs = {"A": [[1, 2], [3, 4]], "B": [[5, 6], [7, 8]]}
    print("Exhaustive peak histogram:", peak_histogram(tiny))
    print("Threshold witness:", replay(tiny, inputs, threshold.capacity,
                                       emit_moves_for_grouped_updates(tiny, [threshold.order])))
    program = gemm(8, 8, 8)
    matrix = [[1] * 8 for _ in range(8)]
    tiled = replay(program, {"A": matrix, "B": matrix}, 8, tile_gemm_output(program, 2))
    strongest = phase_bounds(program, "C", 8)[0]
    print(f"8-by-8 at S=8: phase lower bound {three_projection_bound(program, 'C', 8)} at X=24 and {strongest.value}"
          f" at the strongest integer budget X={strongest.budget}; tiled schedule traffic {tiled.traffic}")

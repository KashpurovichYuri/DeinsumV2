# Expand Table 2 source coverage

Status: proposed. Keep independent of the single-statement solver.

Use the existing [38-row census](../../../papers/notes/soap-table2.md#table-2-targets)
as the acceptance register. Each row needs a source revision, original
loop nest, exact declared axes/parameters, initial/final values, omitted or
transformed updates, and independent arithmetic/traffic checks. Keep
paper expressions and the pinned DaCe variants as separate expectations.

Start with ATAX, BiCG, GESUMMV and MVT (shared inputs and linear-intensity
controls); next introduce actual Jacobi-1D with both sweeps. Mark any
unsupported write pattern or dependency rather than substituting a
different program without evidence. The symbolic engine must not read
the expected Table 2 terms. Do not count rows whose declarations are
changed models as reproduced source rows.

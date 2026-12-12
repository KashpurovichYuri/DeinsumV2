# Upstream SOAP reproduction

## gemm: `ik,kj->ij`

- solver: `open`; complete: True
- path upstream chose: `ik,kj->ij`; matches ours: True
- total Q with this solver: `2*S0*S1*S2/sqrt(Ss)`

| phase | group | `Dom_size` | `H_size` | `V` | branch | `rhoOpts` | `Q` |
|---|---|---|---|---|---|---|---|
| build_statement_graph | `contraction_inp0_inp1` | `i*j + i*k + j*k` | `i*j*k` | `S0*S1*S2` | solver | `sqrt(Ss)/2` | `2*S0*S1*S2/sqrt(Ss)` |
| compare_statement_groups | `out0_1` | `i*j + i*k + j*k` | `i*j*k` | `S0*S1*S2` | solver | `sqrt(Ss)/2` | `2*S0*S1*S2/sqrt(Ss)` |

- tile for `out0_1`: inner ['sqrt(Ss)', 'sqrt(Ss)', 'streaming'], outer ['sqrt(3)*sqrt(Ss)/3', 'sqrt(3)*sqrt(Ss)/3', '3*S0*S1*S2/(Ss*p)'], streaming `k`
- decomposition of `out0_1` at eight words: local domain ['8', '8', '8'], grid ['1', '1', '1']

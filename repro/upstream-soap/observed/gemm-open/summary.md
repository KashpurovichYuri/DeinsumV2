# Upstream SOAP reproduction

## gemm: `ik,kj->ij`

- solver: `open`; complete: True
- path upstream chose: `ik,kj->ij`; matches ours: True
- total Q with this solver: `2*S0*S1*S2/sqrt(Ss)`

- harness commit `e5ad976c3558e696d18dc45fb9c76ea3c56e5ea9`, tree clean: True
- upstream `repro/upstream-soap/build/dace` at `7688e07e522aaeeae91d216bd856d3fcfa2b9a97`, which is the pin: True, tree clean: True
- invoked as `repro/upstream-soap/capture.py --example gemm --solver open --out observed/gemm-open` from `repro/upstream-soap`, hash seed `0`
- host `Kashpur`, Python 3.10.22, SymPy 1.9, opt_einsum 3.4.0, git version 2.56.1

| phase | group | `Dom_size` | `H_size` | `V` | branch | `rhoOpts` | `Q` |
|---|---|---|---|---|---|---|---|
| build_statement_graph | `contraction_inp0_inp1` | `i*j + i*k + j*k` | `i*j*k` | `S0*S1*S2` | solver | `sqrt(Ss)/2` | `2*S0*S1*S2/sqrt(Ss)` |
| compare_statement_groups | `out0_1` | `i*j + i*k + j*k` | `i*j*k` | `S0*S1*S2` | solver | `sqrt(Ss)/2` | `2*S0*S1*S2/sqrt(Ss)` |
| generator | `contraction_inp0_inp1` | `i*j + i*k + j*k` | `i*j*k` | `S0*S1*S2` | solver | `sqrt(Ss)/2` | `2*S0*S1*S2/sqrt(Ss)` |
| generator | `out0_1` | `i*j + i*k + j*k` | `i*j*k` | `S0*S1*S2` | solver | `sqrt(Ss)/2` | `2*S0*S1*S2/sqrt(Ss)` |

- tile for `out0_1`: inner ['sqrt(Ss)', 'sqrt(Ss)', 'streaming'], outer ['sqrt(3)*sqrt(Ss)/3', 'sqrt(3)*sqrt(Ss)/3', '3*S0*S1*S2/(Ss*p)'], streaming `k`
- decomposition of `out0_1` at eight words: local domain ['8', '8', '8'], grid ['1', '1', '1']
- the public generator, given the string alone at extent 10: path `ik,kj->ij`; matches ours: True; a program of 96 lines, which is kept and not run
- grids of `out0_1` as the generator samples them, at 1024 words and extents: 1: ['1', '1', '1'], 2: ['1', '1', '2'], 4: ['1', '2', '2'], 8: ['2', '2', '2']; upstream printed: Using all 1 processors. / Using all 2 processors. / Using all 4 processors. / Using all 8 processors.

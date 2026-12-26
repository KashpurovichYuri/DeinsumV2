# Upstream SOAP reproduction

## fusion: `ijk,k,j->i`

- solver: `open`; complete: False
- path upstream chose: `ijk,k->ij -> ij,j->i`; matches ours: True
- total Q with this solver: `S0*S1*(S2 + 1)`

- harness commit `e5ad976c3558e696d18dc45fb9c76ea3c56e5ea9`, tree clean: True
- upstream `repro/upstream-soap/build/dace` at `7688e07e522aaeeae91d216bd856d3fcfa2b9a97`, which is the pin: True, tree clean: True
- invoked as `repro/upstream-soap/capture.py --example fusion --solver open --out observed/fusion-open` from `repro/upstream-soap`, hash seed `0`
- host `Kashpur`, Python 3.10.22, SymPy 1.9, opt_einsum 3.4.0, git version 2.56.1

| phase | group | `Dom_size` | `H_size` | `V` | branch | `rhoOpts` | `Q` |
|---|---|---|---|---|---|---|---|
| build_statement_graph | `contraction_inp0_inp1` | `i*j*k + i*j` | `i*j*k` | `S0*S1*S2` | constant_intensity | `1` | `S0*S1*S2` |
| build_statement_graph | `contraction_out0_inp2` | `i*j + i + j` | `i*j` | `S0*S1` | constant_intensity | `1` | `S0*S1` |
| compare_statement_groups | `out1_1` | `i*j + i + j` | `i*j` | `S0*S1` | constant_intensity | `1` | `S0*S1` |
| compare_statement_groups | `out1_1;out0_1` | `i*j*k` | `i*j*k` | `S0*S1*S2` | constant_intensity | `1` | `S0*S1*S2` |
| compare_statement_groups | `out0_1` | `i*j*k + i*j` | `i*j*k` | `S0*S1*S2` | constant_intensity | `1` | `S0*S1*S2` |
| generator | `contraction_inp2_inp1` | `j + k` | `j*k` | `S1*S2` | solver | `Ss` | `S1*S2/Ss` |
| generator | `contraction_inp0_out0` | `i*j*k + j*k` | `i*j*k` | `S0*S1*S2` | constant_intensity | `1` | `S0*S1*S2` |
| generator | `out1_1` | `i*j*k + j*k` | `i*j*k` | `S0*S1*S2` | constant_intensity | `1` | `S0*S1*S2` |
| generator | `out1_1;out0_1` | `i*j*k` | `i*j*k` | `S0*S1*S2` | constant_intensity | `1` | `S0*S1*S2` |

- **failed:** generator: ValueError: 'SiG0' is not in list
- decomposition of `out1_1` at eight words: no tile: this group returned before reaching a solver
- decomposition of `out0_1` at eight words: no tile: this group returned before reaching a solver
- grids of `out1_1` as the generator samples them: no tile: this group returned before reaching a solver
- grids of `out0_1` as the generator samples them: no tile: this group returned before reaching a solver

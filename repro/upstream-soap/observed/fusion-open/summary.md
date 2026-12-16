# Upstream SOAP reproduction

## fusion: `ijk,k,j->i`

- solver: `open`; complete: True
- path upstream chose: `ijk,k->ij -> ij,j->i`; matches ours: True
- total Q with this solver: `S0*S1*(S2 + 1)`

- harness commit `45d3f2889134a524039ebc929f64f85e47b5b632`, tree clean: True
- upstream `repro/upstream-soap/build/dace` at `7688e07e522aaeeae91d216bd856d3fcfa2b9a97`, which is the pin: True, tree clean: True
- invoked as `repro/upstream-soap/capture.py --example fusion --solver open --out observed/fusion-open` from `repro/upstream-soap`, hash seed `0`
- host `host01`, Python 3.10.22, SymPy 1.9, opt_einsum 3.4.0, git version 2.56.1

| phase | group | `Dom_size` | `H_size` | `V` | branch | `rhoOpts` | `Q` |
|---|---|---|---|---|---|---|---|
| build_statement_graph | `contraction_inp0_inp1` | `i*j*k + i*j` | `i*j*k` | `S0*S1*S2` | constant_intensity | `1` | `S0*S1*S2` |
| build_statement_graph | `contraction_out0_inp2` | `i*j + i + j` | `i*j` | `S0*S1` | constant_intensity | `1` | `S0*S1` |
| compare_statement_groups | `out1_1` | `i*j + i + j` | `i*j` | `S0*S1` | constant_intensity | `1` | `S0*S1` |
| compare_statement_groups | `out1_1;out0_1` | `i*j*k` | `i*j*k` | `S0*S1*S2` | constant_intensity | `1` | `S0*S1*S2` |
| compare_statement_groups | `out0_1` | `i*j*k + i*j` | `i*j*k` | `S0*S1*S2` | constant_intensity | `1` | `S0*S1*S2` |
- decomposition of `out1_1` at eight words: no tile: this group returned before reaching a solver
- decomposition of `out0_1` at eight words: no tile: this group returned before reaching a solver

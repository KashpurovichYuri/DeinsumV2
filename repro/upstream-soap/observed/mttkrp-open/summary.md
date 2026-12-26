# Upstream SOAP reproduction

## mttkrp: `ijk,jl,kl->il`

- solver: `open`; complete: True
- path upstream chose: `kl,jl->klj -> ijk,klj->il`; matches ours: True
- total Q with this solver: `3*S0*S1*S2*S3/Ss**(2/3)`

- harness commit `e5ad976c3558e696d18dc45fb9c76ea3c56e5ea9`, tree clean: True
- upstream `repro/upstream-soap/build/dace` at `7688e07e522aaeeae91d216bd856d3fcfa2b9a97`, which is the pin: True, tree clean: True
- invoked as `repro/upstream-soap/capture.py --example mttkrp --solver open --out observed/mttkrp-open` from `repro/upstream-soap`, hash seed `0`
- host `Kashpur`, Python 3.10.22, SymPy 1.9, opt_einsum 3.4.0, git version 2.56.1

| phase | group | `Dom_size` | `H_size` | `V` | branch | `rhoOpts` | `Q` |
|---|---|---|---|---|---|---|---|
| build_statement_graph | `contraction_inp2_inp1` | `j*l + k*l` | `j*k*l` | `S1*S2*S3` | solver | `Ss` | `S1*S2*S3/Ss` |
| build_statement_graph | `contraction_inp0_out0` | `i*j*k + i*l + j*k*l` | `i*j*k*l` | `S0*S1*S2*S3` | solver | `sqrt(Ss)/2` | `2*S0*S1*S2*S3/sqrt(Ss)` |
| compare_statement_groups | `out1_1` | `i*j*k + i*l + j*k*l` | `i*j*k*l` | `S0*S1*S2*S3` | solver | `sqrt(Ss)/2` | `2*S0*S1*S2*S3/sqrt(Ss)` |
| compare_statement_groups | `out1_1;out0_1` | `i*j*k + i*l + j*l + k*l` | `i*j*k*l` | `S0*S1*S2*S3` | solver | `Ss**(2/3)/3` | `3*S0*S1*S2*S3/Ss**(2/3)` |
| generator | `contraction_inp2_inp1` | `j*l + k*l` | `j*k*l` | `S1*S2*S3` | solver | `Ss` | `S1*S2*S3/Ss` |
| generator | `contraction_inp0_out0` | `i*j*k + i*l + j*k*l` | `i*j*k*l` | `S0*S1*S2*S3` | solver | `sqrt(Ss)/2` | `2*S0*S1*S2*S3/sqrt(Ss)` |
| generator | `out1_1` | `i*j*k + i*l + j*k*l` | `i*j*k*l` | `S0*S1*S2*S3` | solver | `sqrt(Ss)/2` | `2*S0*S1*S2*S3/sqrt(Ss)` |
| generator | `out1_1;out0_1` | `i*j*k + i*l + j*l + k*l` | `i*j*k*l` | `S0*S1*S2*S3` | solver | `Ss**(2/3)/3` | `3*S0*S1*S2*S3/Ss**(2/3)` |

- tile for `out1_1;out0_1`: inner ['Ss**(1/3)', 'streaming', 'Ss**(1/3)', 'Ss**(2/3)/2'], outer ['2**(1/3)*5**(2/3)*Ss**(1/3)/5', '5*2**(2/3)*5**(1/3)*S0*S1*S2*S3/(2*Ss**(4/3)*p)', '2**(1/3)*5**(2/3)*Ss**(1/3)/5', '2**(2/3)*5**(1/3)*Ss**(2/3)/10'], streaming `j`
- decomposition of `out1_1;out0_1` at eight words: local domain ['8', '8', '8', '8'], grid ['1', '1', '1', '1']
- the public generator, given the string alone at extent 10: path `kl,jl->klj -> ijk,klj->il`; matches ours: True; a program of 104 lines, which is kept and not run
- grids of `out1_1;out0_1` as the generator samples them, at 1024 words and extents: 1: ['1', '1', '1', '1'], 2: ['1', '1', '2', '1'], 4: ['1', '2', '2', '1'], 8: ['2', '2', '2', '1']; upstream printed: Using all 1 processors. / Using all 2 processors. / Using all 4 processors. / Using all 8 processors.

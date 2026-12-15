# Upstream SOAP reproduction

## mttkrp: `ijk,jl,kl->il`

- solver: `open`; complete: True
- path upstream chose: `kl,jl->klj -> ijk,klj->il`; matches ours: True
- total Q with this solver: `3*S0*S1*S2*S3/Ss**(2/3)`

| phase | group | `Dom_size` | `H_size` | `V` | branch | `rhoOpts` | `Q` |
|---|---|---|---|---|---|---|---|
| build_statement_graph | `contraction_inp2_inp1` | `j*l + k*l` | `j*k*l` | `S1*S2*S3` | solver | `Ss` | `S1*S2*S3/Ss` |
| build_statement_graph | `contraction_inp0_out0` | `i*j*k + i*l + j*k*l` | `i*j*k*l` | `S0*S1*S2*S3` | solver | `sqrt(Ss)/2` | `2*S0*S1*S2*S3/sqrt(Ss)` |
| compare_statement_groups | `out1_1` | `i*j*k + i*l + j*k*l` | `i*j*k*l` | `S0*S1*S2*S3` | solver | `sqrt(Ss)/2` | `2*S0*S1*S2*S3/sqrt(Ss)` |
| compare_statement_groups | `out1_1;out0_1` | `i*j*k + i*l + j*l + k*l` | `i*j*k*l` | `S0*S1*S2*S3` | solver | `Ss**(2/3)/3` | `3*S0*S1*S2*S3/Ss**(2/3)` |

- tile for `out1_1;out0_1`: inner ['Ss**(1/3)', 'streaming', 'Ss**(1/3)', 'Ss**(2/3)/2'], outer ['2**(1/3)*5**(2/3)*Ss**(1/3)/5', '5*2**(2/3)*5**(1/3)*S0*S1*S2*S3/(2*Ss**(4/3)*p)', '2**(1/3)*5**(2/3)*Ss**(1/3)/5', '2**(2/3)*5**(1/3)*Ss**(2/3)/10'], streaming `j`
- decomposition of `out1_1;out0_1` at eight words: local domain ['8', '8', '8', '8'], grid ['1', '1', '1', '1']

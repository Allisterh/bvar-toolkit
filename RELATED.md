# Related Implementations

Every core function of this repository has a Python twin in bvar-toolkit-python. Many of the
models can also be estimated in R and Python with the code of the book *Bayesian
Macroeconometrics: Methods and Applications* (Chapman & Hall/CRC, 2027). Four of the models of
[Chan (2020a)](CITING.md#chan-2020a) are also in the R package `bvars`. The asymmetric conjugate
prior of [Chan (2022)](CITING.md#chan-2022) is in the R package `acpbvar` and in MATLAB code that
adds the pandemic priors of Cascaldi-Garcia (2022). The precision sampler of Chan and Jeliazkov
(2009) is a MATLAB function in statespace-toolkit.

## The Python Version bvar-toolkit-python

[bvar-toolkit-python](https://github.com/joshuaccchan/bvar-toolkit-python) has the 118
functions of `core/` under the same names and with the same arguments: `bvar.util.build_lags`
here is `bvt.util.build_lags` there, after `import bvar_toolkit as bvt`. Its tests compare each
function with test cases exported from this repository, including draws on a stream of random
numbers shared by the two languages, and its `PARITY.md` lists how closely each one agrees. It
also has the six tutorials and the eight how-to guides, with Python code. The replication
packages and the examples are not ported.

## The Book's R and Python Code

The [book's repository](https://github.com/joshuaccchan/bayesian-macroeconometrics) has MATLAB,
R and Python code for all fourteen chapters, and the R and Python scripts mirror the MATLAB
ones script for script. They are separate programs from the functions here, with their own
data, prior settings and chain lengths. The table lists them by chapter and notes where a
model differs from its counterpart here.

| Model or method | In this repository | In the book's code |
|---|---|---|
| Precision sampler for state space models | `replications/chan_jeliazkov2009_statespace`, `bvar.util.diffmat`; ex01, a local level model | Chapter 9 ([R][r09], [Python][p09]): `UC_AR`, a local level model with an AR(1) cycle, and `UC_output_gap`, a trend-cycle decomposition of GDP, both drawing the trend with the precision sampler |
| Stochastic volatility by the auxiliary mixture sampler | `bvar.sv.ksc_rw_h0`, `ksc_ar1_mean`; ex02 | Chapter 10 ([R][r10], [Python][p10]): `SVRW`, the same update for random-walk log-volatilities, and `SVRW_YEN`, which estimates that model on yen returns. Chapter 13 ([R][r13], [Python][p13]): `SVAR1`, the same update for stationary AR(1) log-volatilities |
| Unobserved components model with stochastic volatility | `UC.m` in `replications/chan_jeliazkov2009_statespace`, with stochastic volatility in the transitory component only | Chapter 10 ([R][r10], [Python][p10]): `UCSV`, the model of Stock and Watson (2007), with stochastic volatility in both the trend and the transitory component |
| Minnesota and natural conjugate priors | `bvar.priors.minn`, `bvar.priors.niw`; ex03 | Chapter 12 ([R][r12], [Python][p12]): `Minn_NCP`, the natural conjugate prior elicited Minnesota-style, and `VAR_NCP`, which forecasts with it and computes the marginal likelihood. Chapter 13 ([R][r13], [Python][p13]): `Minn_indep`, the independent Minnesota prior. Chapter 14 ([R][r14], [Python][p14]): `pred_largeVAR_NCP` |
| Asymmetric conjugate prior | `bvar.priors.acp_stru`, `acp_redu`, `acp_opt_kappa`, `bvar.ml.acp`; `replications/chan2022_qe_acp` | Chapter 12 ([R][r12], [Python][p12]): `ml_VAR_ACP`, the closed-form marginal likelihood, and `VAR_ACP_kappa`, which chooses the shrinkage hyperparameters by maximizing it over a grid |
| Common stochastic volatility | `bvar.sv.csv_armh`; ex05; model 3 of `replications/chan2020_jbes_kronecker` | Chapter 14 ([R][r14], [Python][p14]): `pred_largeVAR_CSV`, the VAR with common stochastic volatility under a natural conjugate prior, and `sample_CSV_h_ARMH`, the ARMH step for the volatility path that `csv_armh` implements |
| Cholesky stochastic volatility | `bvar.models.var_sv` with `'model'` set to `'CS'`, `bvar.samplers.eq_tri_cs`, `alp_tri_cs`; ex04 | Chapter 14 ([R][r14], [Python][p14]): `pred_largeVAR_SV`, with stationary AR(1) log-volatilities, as here. Chapter 13 ([R][r13], [Python][p13]): `pred_VAR_SV`, with random-walk log-volatilities |
| Order-invariant stochastic volatility | `bvar.models.var_sv`, `bvar.structural.b0_row_sampler`, `bvar.samplers.eq_svar_oi`, `eq_var_oi`; ex06; `replications/chan_koop_yu2024_jbes_oisv` | Chapter 13 ([R][r13], [Python][p13]): `pred_VAR_OISV`; `sample_B0`, the row-by-row draw of the impact matrix that `b0_row_sampler` implements; and `compare_VAR_SV`, which compares the forecasts of the homoskedastic, Cholesky and order-invariant models. Chapter 14 ([R][r14], [Python][p14]): `pred_largeVAR_OISV` |
| Factor stochastic volatility | `bvar.samplers.factor_fsv`, `eq_fsv_load`; ex07 | Chapter 14 ([R][r14], [Python][p14]): `pred_largeVAR_FSV`. It leaves the loadings unrestricted and gives the factor log-volatilities zero means, where ex07 sets the diagonal of the loadings to one, with zeros above it, and gives the factor log-volatilities free means; the covariance matrix is the same either way |
| Recursive forecast evaluation | `bvar.forecast.iterate`, `bvar.forecast.tables`; ex10 | Chapter 14 ([R][r14], [Python][p14]): `forecast_largeVAR`, which compares eight specifications of a 25-variable VAR |

The Chapter 14 samplers `pred_largeVAR_SV` and `pred_largeVAR_OISV` take the prior on the VAR
coefficients as an argument. Their option `'mahp'` has the form of the prior in
`bvar.models.var_sv`, a Minnesota-type prior with half-Cauchy global and local scales. The
Minnesota-type normal-gamma prior of [Chan (2021)](CITING.md#chan-2021), used in ex10 and
`replications/chan2021_ijf_mahp`, is not among the options.

The book's code has no counterpart of the hybrid TVP-VAR of ex08, which is in structural form,
while Chapter 13 treats the TVP-VAR in reduced form. Nor does it have the sign-restriction
algorithms of ex11, ex12 and `replications/chan_matthes_yu2026_qe_svarsign`, or the models
of the three packages that use automatic differentiation (`replications/cjz*`).

## The R Package bvars

[`bvars`](https://cran.r-project.org/package=bvars), by Rui Liu, Andrés Ramirez Hassan and
Tomasz Woźniak, is on CRAN. Its description lists the Bayesian VAR of Chan (2020a) with a
Minnesota prior and normal or Student-t errors, homoskedastic or with a common stochastic
volatility, centered or non-centered, together with the model of
[Shang, Wang and Woźniak (2026)](https://doi.org/10.48550/arXiv.2608.28087). These are models
1, 2, 3 and 5 of `replications/chan2020_jbes_kronecker`: BVAR, BVAR-t, BVAR-CSV and
BVAR-t-CSV. The moving average errors of models 4 and 6 to 8 are not in the description. The
package also computes density forecasts and forecast error variance decompositions, and it
shares its objects and workflow with `bsvars`, `bsvarSIGNs` and `bpvars`; see
[bsvars.org/bvars](https://bsvars.org/bvars/).

## The R Package acpbvar

[`acpbvar`](https://cran.r-project.org/package=acpbvar), by Federica Ursillo, is on CRAN. It
estimates a structural VAR under the asymmetric conjugate prior of Chan (2022). As in
`bvar.priors.acp_stru` and `acp_redu`, the prior can be elicited on the structural or the
reduced form. Like `bvar.priors.acp_opt_kappa`, the package chooses the own-lag and cross-lag
shrinkage hyperparameters by maximizing the closed-form marginal likelihood. It draws from the
posterior equation by equation. It identifies shocks by sign restrictions on the impulse
responses, with the algorithm of Rubio-Ramírez, Waggoner and Zha (2010). One of its vignettes
identifies the monetary policy shock of Uhlig (2005), as ex12 does here. It has no forecasting
functions. The source code is at
[github.com/ursillofederica/acpbvar](https://github.com/ursillofederica/acpbvar).

## The MATLAB Code of pandemic_priors

[pandemic_priors](https://github.com/dcascaldi/pandemic_priors), by Danilo Cascaldi-Garcia,
implements the pandemic priors of
[Cascaldi-Garcia (2022)](https://doi.org/10.17016/ifdp.2022.1352), a Minnesota prior with time
dummies for the pandemic period. Its folder
[`Asymmetric Priors + Pandemic Priors`](https://github.com/dcascaldi/pandemic_priors/tree/main/Other_implementations/Asymmetric%20Priors%20%2B%20Pandemic%20Priors)
adds the dummies to the asymmetric conjugate prior of Chan (2022). Its `utility` folder has
copies of the functions of the replication package that `replications/chan2022_qe_acp/legacy`
archives, and versions ending in `_pp` that include the dummies. The script
`main_PP.m` estimates a monthly VAR with eight variables and 12 lags, with one dummy for each
month from March to August 2020. It chooses the two shrinkage hyperparameters and a third, which
scales the prior variance of the dummy coefficients, by maximizing the marginal likelihood.

## The MATLAB Library statespace-toolkit

[statespace-toolkit](https://github.com/joshuaccchan/statespace-toolkit), the companion library
for Bayesian state space models, has the precision sampler of
`replications/chan_jeliazkov2009_statespace` as the function `ssm.simulate_states`. Its ex01
applies the function to a local level model and checks the draws against a Kalman smoother.
The replication packages it archives include unobserved components models with stochastic
volatility, among them those of Chan (2013) and Chan (2018).

[r09]: https://github.com/joshuaccchan/bayesian-macroeconometrics/tree/main/code/R/chapter09
[p09]: https://github.com/joshuaccchan/bayesian-macroeconometrics/tree/main/code/python/chapter09
[r10]: https://github.com/joshuaccchan/bayesian-macroeconometrics/tree/main/code/R/chapter10
[p10]: https://github.com/joshuaccchan/bayesian-macroeconometrics/tree/main/code/python/chapter10
[r12]: https://github.com/joshuaccchan/bayesian-macroeconometrics/tree/main/code/R/chapter12
[p12]: https://github.com/joshuaccchan/bayesian-macroeconometrics/tree/main/code/python/chapter12
[r13]: https://github.com/joshuaccchan/bayesian-macroeconometrics/tree/main/code/R/chapter13
[p13]: https://github.com/joshuaccchan/bayesian-macroeconometrics/tree/main/code/python/chapter13
[r14]: https://github.com/joshuaccchan/bayesian-macroeconometrics/tree/main/code/R/chapter14
[p14]: https://github.com/joshuaccchan/bayesian-macroeconometrics/tree/main/code/python/chapter14

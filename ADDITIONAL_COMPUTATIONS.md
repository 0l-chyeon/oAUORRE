# Second-round reviewer verification

The final verification consists of four checks: (1) Hankel versus Hermite at degrees 4, 6 and 8; (2) Monte Carlo quantile precision; (3) the Lugannani–Rice mean limit and saddlepoint quantiles; (4) residual degrees of freedom.

## Reproduction

From the repository root, install the dependencies and run:

```bash
python3 -m pip install -r requirements.txt
python3 additional_computing.py
```

The default run includes the full LR reproduction (Tables 5, 7, 9, 10 and 11).
Run a selected check with `python3 additional_computing.py hankel`, `mc`, `lr`, or `df`
(or specify multiple check names). Use `python3 additional_computing.py --skip-full-lr`
for a quicker run omitting Tables 7, 9, 10 and 11.

All diagnostic output is written by default to `results/revision2/`; override
with `--output PATH`. The five CSV snapshots in `table_result/`
are the original first-revision comparison inputs, not new results.
Override them with `--baseline PATH` if required. The original production
functions and generated first-revision CSVs are not overwritten.

## Hankel degree 4, 6, 8

44 targets as in the previous study, with eight canonical moments and common N=400 input windows for all polynomial degrees. Compare 5x5, 7x7, and 9x9 Hankel systems in raw and standardized coordinates. The Hermite coefficients for degree 8 are independently formed by E[He_n(Z)]/n! from the standardized cumulants, and checked against the existing production formula for degrees 4 and 6. Decimal100 is an independent high-precision *linear system* reference. The exact moment integrals themselves use the existing float64 integration; N=500 sensitivity is separately recorded. The higher degree is an exploratory conditioning diagnostic only; the original PAN implementation remains degree <=6. A grid check is not an analytic certificate of global positivity.

## Monte Carlo

1,000,000 IID draws, six primary Table 5 targets and four controlled targets. Recheck ten, twenty, fifty, one hundred batches and independent binomial-rank pointwise 95% intervals. Relative MC SE uses |q-mean|. A new batch partition does not change the full-sample quantile. Table 5 comparison uses the original CSV where available.

## LR formula

The continuous upper-tail limit is 1/2 - gamma1/(6 sqrt(2 pi)). Evaluate the actual production sp_curve at t=0 and compare it with an independent algebraically rationalized, cancellation-resistant version of the ordinary LR expression. For each of 44 inputs and J=4 and 6, replace every |t|<0.002 upper-tail entry by NaN and recompute the quantiles. The code's q_sp selects t>0.002 or t<-0.002, so the mean correction is not used by the quantile inversion. Density plots use the density returned by sp_curve, not the LR tail array. This reasoning applies to all current production quantile calls, including inference. The actual Table 5 SP4/SP6 quantiles are independently recomputed against the original CSV; the default run also reruns the additional SP-dependent tables. This does not prove what an unavailable pre-revision historical script used.

## Degrees of freedom

For all five data sets, independently construct [1, Z] with the standardized predictors Z and fit OLS via least squares. Verify its rank p+1, regression slopes, residual sum of squares and unbiased residual variance against the current fit_model. Simulate independent Gaussian errors in observation space and project onto the residual subspace (200,000 draws per data set); compare the empirical mean and variance of the residual sum of squares scaled by sigma² with chi-square(df).
- The no-intercept theoretical model has nu=n-p.
- The centred/standardized data with an estimated intercept and p slope predictors have nu=n-p-1.
- The general convention is nu=n-rank(D), D the actual fitted full design matrix. In the canonical centred model the slopes still number p. Do not blindly redefine p or change p in the ridge numerator.
- The real-data simulation and exact moments receive f.v from the actual fit; the controlled study supplies nu directly (8 or 50), not from a fictional sample size.
- The manuscript should distinguish these conventions and write the residual variance and chi-square law using nu in Sections 2.3, 2.4 and 5.2 (and any remaining relevant mentions). No original manuscript was edited.

## Output CSV index

All paths are relative to `results/revision2/`.

| Directory | CSV filename | Contents |
|---|---|---|
| 01_hankel | hankel_degree_4_6_8_all_comparisons.csv | 528 comparisons: 44 cases × 3 degrees × 2 bases × 2 solvers |
| 01_hankel | hankel_hermite_raw_float64_case_comparison.csv | 44 cases, with all 132 raw float64 degree comparisons in wide format |
| 01_hankel | hankel_hermite_polynomial_coefficients.csv | Individual polynomial coefficients and differences |
| 01_hankel | hankel_conditioning_and_error_summary.csv | Summary by degree, basis and solver |
| 01_hankel | poisson_moment_input_sensitivity_N400_N500.csv | Moment-input sensitivity at truncation N=400 and N=500 |
| 02_monte_carlo | quantile_batch_standard_errors_and_rank_confidence_intervals.csv | 320 target/batch/tail combinations |
| 02_monte_carlo | quantile_precision_summary_by_batch.csv | Median and maximum relative Monte Carlo SE by batch count |
| 02_monte_carlo | quantile_precision_summary_by_case_type_batch_tail.csv | Summary split by case type, batch count and tail |
| 03_lugannani_rice | mean_limit_formula_verification.csv | Mean-limit and near-mean comparisons |
| 03_lugannani_rice | mean_region_quantile_invariance.csv | 88 SP4/SP6 cases; exclusion of near-mean values |
| 03_lugannani_rice | table05_saddlepoint_quantile_reproduction.csv | 96 original Table 5 SP4/SP6 quantile comparisons |
| 03_lugannani_rice | tables07_09_10_11_saddlepoint_reproduction.csv | Column-level checks against reference snapshots |
| 03_lugannani_rice/recomputed_first_revision_tables | table07_controlled.csv, table09_sensitivity.csv, table10_misspecification.csv, table11_inference.csv | Recomputed first-revision tables, retained with original manuscript table numbering |
| 04_residual_df | residual_df_and_independent_ols_comparison.csv | Five data sets; rank, degrees of freedom, and independent OLS checks |
| 04_residual_df | residual_chi_square_monte_carlo_validation.csv | Five data sets; empirical vs theoretical chi-square moments |

The Hankel and Monte Carlo figures are in their corresponding directories.
`environment.json` records the versions, sample sizes and selected checks.
The full run uses the existing production functions and does not change
the estimator, the manuscript or the first-revision reproduction script.

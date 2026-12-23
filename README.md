# oAUORRE: moment-based density approximation

Python code for the paper

> C.-Y. Lee and H.-T. Ha, *Moment-Based Density Approximation for the Operational
> Almost-Unbiased Ordinary Ridge Regression Estimator*.

The operational almost-unbiased ordinary ridge regression estimator (oAUORRE) plugs the
Lawless–Wang biasing parameter into the almost-unbiased ridge estimator. Its exact density is
intractable, but its integer moments are available in closed form. This code computes those
moments and uses them to approximate the density, distribution function, quantiles and tail
probabilities of each coefficient. It also reproduces every table and figure in Section 6 of the paper.

## Repository structure

| Order | File or directory | Purpose |
|---|---|---|
| Setup | `requirements.txt` | Python dependencies |
| Input | `data/` | Five benchmark data sets |
| Input | `table_result/` | Five reference CSVs for the additional verification |
| Core | `oauorre.py` | Exact moments, cumulants, density approximations and simulation |
| Core | `datasets.py` | Loads and fits the benchmark data sets |
| 1 | `reproduce.py` | Reproduces the paper's numerical results |
| 2 | `make_supplement.py` | Generates the supplementary material |
| 3 | `additional_computing.py` | Runs the four additional reviewer-requested verification checks |
| Guide | [ADDITIONAL_COMPUTATIONS.md](ADDITIONAL_COMPUTATIONS.md) | Methods and output index of the additional verification |

## Installation and execution order

Run the following commands from the repository root. Python 3.10 or later
is recommended.

```bash
# Setup: install dependencies (once)
python3 -m pip install -r requirements.txt

# Step 1: reproduce the main numerical study
python3 reproduce.py

# Step 2: generate the supplementary material
python3 make_supplement.py

# Step 3: reproduce the additional verification checks
python3 additional_computing.py
```

- `oauorre.py` and `datasets.py` are imported modules; they do not need to be run separately.
- Step 2 requires Step 1.
- Step 3 is independent of Steps 1–2 because its reference CSVs are included in
  `table_result/`. It can be run directly after setup if only the additional
  computations are needed.
- All newly computed tables and figures are written to `results/`:
  the main results directly, supplementary
  material in `results/supplementary/`, and additional checks in
  `results/revision2/`. The reference CSVs are not overwritten.

## Use with your own data

```python
import numpy as np
import oauorre as oa
from datasets import load

X, y = load("BodyFat")                 # any (n, p) regressors without intercept, and a response
f = oa.fit_model(X, y)                 # standardised regressors, canonical form, Lawless-Wang k

K, G = oa.canonical_exact(f)           # exact cumulants and exposures of the canonical coordinates
Kc = oa.aggregate(f.Q, K)              # cumulants of the original (standardised) coefficients

j = f.names.get_loc("Triceps")
mean, sd, g = oa.standardized(Kc[j])   # g[0] = skewness, g[1] = excess kurtosis
print("exposures:", G[:, 0].round(3))
print("skewness, excess kurtosis:", g[:2].round(3))
print("min P4:", oa.pan_poly_min(g).round(2))      # negative: PAN4 is not a density, do not use it

alpha = np.array([0.01, 0.05])
for method, quantiles in oa.METHODS.items():
    upper, lower = quantiles(g, alpha)             # standardised quantiles
    print(f"{method:7s} upper {mean + sd * upper}  lower {mean + sd * lower}")
```

Points to keep in mind:

- The fitted values are treated as the true parameters of a Gaussian linear model, so the results
  describe the sampling distribution under the fitted model.
- Results for canonical coordinates are exact up to numerical error. Results for original
  coefficients use cumulant aggregation (Eq. 49), which is an approximation.
- `NaN` means that a method has no quantile at that level.
- To work from parameters instead of data, call `exact_moments(p, nu, lambda_i, beta_i, sigma2, theta2)`.

## Reproducing the paper

```
python3 reproduce.py          # all parts; runtime depends on the machine
python3 reproduce.py data     # alternatively, run selected parts: data, grid, controlled, sensitivity, inference
```

| Paper | Output in `results/` | Part |
|---|---|---|
| Table 2, shape of the original coefficients | `table02_shape.csv` | data |
| Table 3, accuracy of cumulant aggregation | `table03_ca_accuracy.csv` | data |
| Table 4, moment validation | `table04_moment_validation.csv` | data |
| Table 5, quantiles (also 2.5% and 10%) | `table05_quantiles.csv` | data |
| Table 6, comparison with the bootstrap | `table06_bootstrap.csv` | data |
| Table 7, controlled study (also *p* = 10 and other levels) | `table07_controlled.csv` | controlled |
| Table 8, canonical directions | `table08_exposure.csv`, `table08_loadings_*.csv` | data |
| Table 9, sensitivity to the plug-in parameters | `table09_sensitivity.csv` | sensitivity |
| Table 10, misspecified errors | `table10_misspecification.csv` | sensitivity |
| Table 11, size of the tests | `table11_inference.csv` | inference |
| Figures 1–5 | `fig1_skd.png` to `fig5_truncation.png`, `fig5_truncation.csv` | data |
| Figure 6 | `fig6_controlled_errors.png` | controlled |
| Figure 7 | `fig7_grid.png`, `fig7_grid.csv`, `fig7_spearman.csv` | grid |

Random seeds are fixed. Only the computing times in Table 6 depend on the machine. In Figure 5,
"original" and "revised" denote summation windows of about three and of six Poisson standard deviations.

## Data

| File | Data set | R source |
|---|---|---|
| `longley.csv` | Longley macroeconomic data | `datasets::longley` |
| `cement.csv` | Hald cement data | `MASS::cement` |
| `Manpower.csv` | Hospital manpower data | `genridge::Manpower` |
| `mcdonald.csv` | Air pollution and mortality data | `bestglm::mcdonald` |
| `BODYFAT2.csv` | Body fat data | `regclass::BODYFAT2` |

Some columns of `longley.csv` are named and scaled differently from the R version. This does not
affect the results, because the regressors are standardised. The original references are given in the paper.

## Citation

Please cite the paper above if you use this code.

## Supplementary material

After running all parts of the numerical study, generate the submission-ready
supplement (Tables S1–S5), the complete numerical CSV files and the truncation check:

```sh
python3 make_supplement.py
```

Outputs are written to `results/supplementary/`. Table S1 distinguishes exact
canonical moments from cumulant-aggregation (CA) moment approximations for
original coefficients. Table S2 includes the additional 2.5% and 10% quantiles;
the CSV contains all four levels. Table S3 includes all 32 configurations,
four probability levels and seven methods. Tables S4 and S5 contain the full
eigenvector matrices. Unavailable quantiles remain missing (not zero).
PAN4 results outside the positivity region are diagnostics only.

To compare with the earlier revision's CSV files (optional):

```sh
python3 make_supplement.py --baseline /path/to/earlier/results
```

This additionally produces a per-column comparison CSV and a reproduction audit
PDF. Numerical differences are reported, not suppressed; computing times are
excluded from the comparison.

## Second-round reviewer diagnostics

One script reproduces the four final verification checks:

```sh
python3 additional_computing.py
```

Run a selected check, for example `python3 additional_computing.py hankel`, or use
`python3 additional_computing.py --skip-full-lr` to omit the longer LR table rerun.
Results are isolated in `results/revision2/`, with separate folders for
Hankel/Hermite, Monte Carlo precision, Lugannani–Rice and residual degrees
of freedom. The original CSV snapshots used for LR reproduction comparisons
are in `table_result/`. See [ADDITIONAL_COMPUTATIONS.md](ADDITIONAL_COMPUTATIONS.md) for
the complete output index, commands, scope and limitations.

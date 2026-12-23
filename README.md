# oAUORRE: moment-based density approximation

Python code for the paper

> C.-Y. Lee and H.-T. Ha, *Moment-Based Density Approximation for the Operational
> Almost-Unbiased Ordinary Ridge Regression Estimator*.

The operational almost-unbiased ordinary ridge regression estimator (oAUORRE) plugs the
Lawless–Wang biasing parameter into the almost-unbiased ridge estimator. Its exact density is
intractable, but its integer moments are available in closed form. This code computes those
moments and uses them to approximate the density, distribution function, quantiles and tail
probabilities of each coefficient. It also reproduces every table and figure in Section 6 of the paper.

## Contents

| File | Purpose |
|---|---|
| `oauorre.py` | The method: exact moments, cumulants and shrinkage exposure; PAN, Cornish–Fisher, Johnson-S<sub>U</sub> and saddlepoint approximations; simulation |
| `datasets.py` | Loads and fits the five benchmark data sets |
| `reproduce.py` | Runs the numerical study and writes tables (CSV) and figures (PNG) to `results/` |
| `make_tables.py` | Converts the CSV files into LaTeX table bodies in `results/tex/` |
| `data/` | The benchmark data sets |

## Installation

Python 3.10 or later:

```
pip install -r requirements.txt
```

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
python reproduce.py          # all parts, about 10 minutes; most of it is the inference part
python reproduce.py data     # or selected parts: data, controlled, grid, sensitivity, inference
python make_tables.py        # LaTeX tables, after all parts have been run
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
python make_supplement.py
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
python make_supplement.py --baseline /path/to/earlier/results
```

This additionally produces a per-column comparison CSV and a reproduction audit
PDF. Numerical differences are reported, not suppressed; computing times are
excluded from the comparison.

## Second-round reviewer diagnostics

One script reproduces the four final verification checks:

```sh
python3 revision2.py
```

Run a selected check, for example `python3 revision2.py hankel`, or use
`python3 revision2.py --skip-full-lr` to omit the longer LR table rerun.
Results are isolated in `results/revision2/`, with separate folders for
Hankel/Hermite, Monte Carlo precision, Lugannani–Rice and residual degrees
of freedom. The original CSV snapshots used for LR reproduction comparisons
are in `reference/first_revision/`. See [REVISION2.md](REVISION2.md) for
the complete output index, commands, scope and limitations.

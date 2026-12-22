"""Distribution of the operational almost-unbiased ordinary ridge regression estimator (oAUORRE).

Exact moments of a canonical coordinate, density / quantile approximations built from its
cumulants (PAN, Cornish-Fisher, Johnson-S_U, saddlepoint), and simulation from the model.
Equation, lemma and proposition numbers refer to the paper (see README.md).

Conventions
    g      standardized cumulants (gamma1, gamma2, kappa5*, kappa6*), as returned by `standardized`
    alpha  array of tail probabilities; the q_* functions return (upper, lower) *standardized*
           quantiles z, so the quantile of the coefficient is mean + sd * z
"""
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import pandas as pd
from numpy.polynomial import Polynomial
from numpy.polynomial.hermite_e import hermeval
from scipy.integrate import quad_vec
from scipy.optimize import least_squares
from scipy.special import betaln, comb, factorial, ndtr, ndtri, poch
from scipy.stats import johnsonsu, norm, poisson


# ----------------------------------------------------------------------------- model
@dataclass
class Fit:
    """Canonical form of a fitted regression; the fitted values serve as the model parameters."""
    names: pd.Index      # regressor names
    X: np.ndarray        # canonical regressors Z Q
    b: np.ndarray        # canonical OLS coefficients
    lam: np.ndarray      # eigenvalues of Z'Z, in decreasing order
    Q: np.ndarray        # eigenvectors (columns)
    v: int               # residual degrees of freedom, n - p - 1
    s2: float            # residual variance
    k: float             # Lawless-Wang biasing parameter
    vif: np.ndarray      # variance inflation factors

    @property
    def p(self):
        return len(self.b)

    def theta(self):
        """Standardized signals theta_i = sqrt(lambda_i) beta_i / sigma."""
        return self.b * np.sqrt(self.lam / self.s2)

    def theta2(self, i):
        """Joint noncentrality of the coordinates other than i (Eq. 16)."""
        return (self.lam @ self.b ** 2 - self.lam[i] * self.b[i] ** 2) / self.s2


def fit_model(X, y, names=None, signs=None):
    """Standardise X, centre y, rotate to canonical form and compute the Lawless-Wang k (Eq. 13).

    X      (n, p) array or DataFrame of regressors, without an intercept column
    signs  optional +-1 per eigenvector, the sign given to its largest loading. Eigenvectors are
           defined only up to sign; fixing it makes seeded simulations reproducible across platforms.
    """
    if names is None:
        names = X.columns if hasattr(X, "columns") else [f"x{j + 1}" for j in range(np.shape(X)[1])]
    z, y = np.asarray(X, float), np.asarray(y, float)
    n, p = z.shape
    if n <= p + 1:
        raise ValueError("at least p + 2 observations are required")
    z = (z - z.mean(0)) / z.std(0)
    y = y - y.mean()
    lam, Q = np.linalg.eigh(z.T @ z)
    lam, Q = lam[::-1], Q[:, ::-1]
    if signs is not None:
        Q = Q * np.sign(Q[abs(Q).argmax(0), np.arange(p)]) * signs
    X = z @ Q
    b = X.T @ y / lam
    v = n - p - 1
    s2 = np.sum((y - X @ b) ** 2) / v
    k = p * s2 / (lam @ b ** 2)
    return Fit(pd.Index(names), X, b, lam, Q, v, s2, k, n * (Q ** 2 @ (1 / lam)))


# ----------------------------------------------------------------------------- exact moments
def exact_moments(p, v, lam_i, beta_i, sig2, theta2, R=6, N=None):
    """Exact raw moments mu_0..mu_R of a canonical oAUORRE coordinate (Eqs. 17-22), and E[g], E[g^2].

    E[g] is the shrinkage exposure (Eq. 37). The distribution depends only on
    (p, nu, lambda_i, beta_i, sigma^2, theta_2).
    The double Poisson series is summed over a window of half-width N around each Poisson mean
    (default: 6 standard deviations + 10 terms, which makes the truncation error negligible).
    """
    means = (lam_i * beta_i ** 2 / (2 * sig2), theta2 / 2)
    widths = [N if N is not None else int(np.ceil(6 * np.sqrt(m) + 10)) for m in means]
    q, t = (np.arange(max(0, round(m) - w), round(m) + w + 1) for m, w in zip(means, widths))
    w = np.outer(poisson.pmf(q, means[0]), poisson.pmf(t, means[1]))
    s = np.add.outer(q, t)
    a = p / 2 + np.arange(s.min(), s.max() + R // 2 + 3)
    logB = betaln(a, v / 2)
    ords = np.arange(1, R + 1)

    def integrand(u):
        g = (u / (u + lam_i * v / p * (1 - u))) ** 2
        dens = np.exp((a - 1) * np.log1p(-u) + (v / 2 - 1) * np.log(u) - logB)[:, None]
        return dens * np.r_[(1 - g) ** ords, g, g ** 2]

    integral = quad_vec(integrand, 0, 1, epsrel=1e-11)[0]
    base = s - s.min()
    mu = np.ones(R + 1)
    for r in ords:
        d, odd = divmod(r, 2)
        G = poch(q + .5 + odd, d)[:, None] * integral[base + d + odd, r - 1]
        mu[r] = (2 * sig2 / lam_i) ** d * beta_i ** odd * np.sum(w * G)
    Eg, Eg2 = (np.sum(w * integral[base, R + m]) for m in (0, 1))
    return mu, Eg, Eg2


def cumulants_from_moments(mu):
    """Cumulants kappa_1..kappa_R from raw moments mu_0..mu_R (Eq. 40 and its higher-order analogues)."""
    R = len(mu) - 1
    K = np.zeros(R)
    for r in range(1, R + 1):
        K[r - 1] = mu[r] - (comb(r - 1, np.arange(r - 1)) * K[:r - 1]) @ mu[r - 1:0:-1]
    return K


def canonical_exact(f, R=6, N=None):
    """Exact cumulants (rows: canonical directions) and (E[g], E[g^2]) for a fitted data set."""
    K, G = np.zeros((f.p, R)), np.zeros((f.p, 2))
    for i in range(f.p):
        mu, Eg, Eg2 = exact_moments(f.p, f.v, f.lam[i], f.b[i], f.s2, f.theta2(i), R, N)
        K[i], G[i] = cumulants_from_moments(mu), (Eg, Eg2)
    return K, G


def aggregate(Q, Kc):
    """Cumulant aggregation (CA, Eq. 49) for original coefficients c_j = sum_i q_ji beta_i:
    kappa_r(c_j) = sum_i q_ji^r kappa_r(beta_i). Cross-cumulants induced by the shared k-hat are omitted."""
    R = Kc.shape[1]
    return np.einsum("jir,ir->jr", Q[:, :, None] ** np.arange(1, R + 1), Kc)


def raw_from_cumulants(K):
    """Raw moments mu_1..mu_4 from cumulants."""
    m, v, s, u = np.asarray(K)[..., :4].T
    return np.array([m, v + m ** 2, s + 3 * m * v + m ** 3, u + 4 * m * s + 3 * v ** 2 + 6 * m ** 2 * v + m ** 4]).T


def standardized(K):
    """Mean, sd, standardized cumulants (gamma1, gamma2, kappa5*, kappa6*, ...)."""
    K = np.asarray(K, float)
    sd = np.sqrt(K[1])
    return K[0], sd, K[2:] / sd ** np.arange(3, len(K) + 1)


# ----------------------------------------------------------------------------- approximations
ZG = np.linspace(-9, 9, 180_001)             # grid of standardized values


def pan_coeffs(g, d):
    """Hermite (Gram-Charlier) coefficients eta_j/j! of the PAN density of degree d <= 6 (Lemma 2)."""
    if not 0 <= d <= 6:
        raise ValueError("PAN is implemented for degrees 0 to 6")
    eta = np.zeros(7)
    eta[0] = 1
    for j in range(3, d + 1):
        eta[j] = g[j - 3] + (10 * g[0] ** 2 if j == 6 else 0)       # eta_6 = kappa6* + 10 gamma1^2
    return (eta / factorial(np.arange(7)))[:d + 1]


def pan_pdf(z, g, d=4):
    """PAN density in standardized units (divide by sd for the density of the coefficient)."""
    return norm.pdf(z) * hermeval(z, pan_coeffs(g, d))


def pan_poly_min(g, d=4):
    """Minimum of the polynomial factor; if it is negative, PAN is not a density."""
    return hermeval(ZG, pan_coeffs(g, d)).min()


def pan_cdf(z, g, d=4):
    """Closed-form PAN CDF in standardized units: Phi(z) - phi(z) sum_j c_j He_{j-1}(z)."""
    c = pan_coeffs(g, d)
    return ndtr(z) - norm.pdf(z) * hermeval(z, c[1:] if d else [0.])


def _invert_tails(F, z, alpha):
    """Upper and lower standardized quantiles from a CDF tabulated on z; NaN if F is not monotone there."""
    up, lo = [], []
    for a in alpha:
        for target, out in ((1 - a, up), (a, lo)):
            j = np.searchsorted(F, target) if np.all(np.diff(F) >= 0) else None
            if j is None:
                # use the monotone branch through the centre
                c = np.argmin(abs(z))
                if target > F[c]:
                    seg = np.arange(c, len(z))
                else:
                    seg = np.arange(c, -1, -1)
                Fs, zs = F[seg], z[seg]
                bad = np.flatnonzero(np.diff(Fs) * np.sign(Fs[-1] - Fs[0]) < 0)
                stop = bad[0] + 1 if len(bad) else len(seg)
                Fs, zs = Fs[:stop], zs[:stop]
                inside = (min(Fs) <= target <= max(Fs))
                out.append(np.interp(target, *(Fs, zs) if Fs[-1] > Fs[0] else (Fs[::-1], zs[::-1])) if inside else np.nan)
            else:
                out.append(np.interp(target, F, z))
    return np.array(up), np.array(lo)


def q_normal(alpha):
    z = -ndtri(alpha)
    return z, -z


def q_pan(g, alpha, d=4):
    """PAN quantiles, and whether the PAN distribution function is monotone (NaN: no such quantile)."""
    F = pan_cdf(ZG, g, d)
    up, lo = _invert_tails(F, ZG, alpha)
    return up, lo, bool(np.all(np.diff(F) >= -1e-15))


def q_cf(g, alpha):
    """Cornish-Fisher quantiles from four cumulants."""
    def cf(z):
        return z + (z ** 2 - 1) * g[0] / 6 + (z ** 3 - 3 * z) * g[1] / 24 - (2 * z ** 3 - 5 * z) * g[0] ** 2 / 36
    z = -ndtri(alpha)
    return cf(z), cf(-z)


@lru_cache(maxsize=None)
def _jsu_params(g1, g2):
    if g2 < 1e-3 or g2 <= 1.5 * g1 ** 2:                    # outside S_U region or numerically normal
        return None

    def res(x):
        a, lb = x
        s, k = johnsonsu.stats(a, np.exp(lb), moments="sk")
        return [float(s) - g1, float(k) - g2]
    sol = least_squares(res, [-np.sign(g1) * .5, np.log(2.0)], xtol=1e-14, ftol=1e-14)
    return tuple(sol.x) if np.max(abs(sol.fun)) < 1e-6 else None


def q_jsu(g, alpha):
    """Quantiles of the Johnson-S_U law with skewness g[0] and excess kurtosis g[1].

    Falls back to normal quantiles where no S_U fit is available (g[1] < 0.001 or g[1] <= 1.5 g[0]^2)."""
    par = _jsu_params(round(float(g[0]), 12), round(float(g[1]), 12))
    if par is None:
        return q_normal(alpha)
    a, b = par[0], np.exp(par[1])
    m, v = johnsonsu.stats(a, b, moments="mv")
    sd = np.sqrt(v)
    return (johnsonsu.ppf(1 - alpha, a, b) - m) / sd, (johnsonsu.ppf(alpha, a, b) - m) / sd


def sp_curve(g, J, t=None):
    """Saddlepoint curve in standardized units from the J-cumulant (Easton-Ronchetti) CGF, Eqs. 42-45.

    The saddlepoint equation is not solved point by point: x is parametrised by t, x = K'(t), on the
    connected interval around 0 where K''(t) > 0 (for J=4 and gamma1^2 < 2 gamma2 this is all of R,
    Proposition 2).  Returns t, x, density (renormalised to integrate to one), upper-tail
    Lugannani-Rice probability, and the normalising constant.
    """
    C = Polynomial(np.r_[0, 0, 1, g[:J - 2]] / factorial(np.arange(J + 1)))
    C1, C2 = C.deriv(), C.deriv(2)
    t = np.linspace(-12, 12, 240_001) if t is None else t
    c2 = C2(t)
    bad_hi = np.flatnonzero((c2 <= 0) & (t > 0))
    bad_lo = np.flatnonzero((c2 <= 0) & (t < 0))
    lo = bad_lo[-1] + 1 if len(bad_lo) else 0
    hi = bad_hi[0] if len(bad_hi) else len(t)
    t, c2 = t[lo:hi], c2[lo:hi]
    x = C1(t)
    dens = np.exp(C(t) - t * x) / np.sqrt(2 * np.pi * c2)
    const = np.trapezoid(dens * c2, t)                      # integral of density dx, dx = K''(t) dt
    with np.errstate(divide="ignore", invalid="ignore"):
        w = np.sign(t) * np.sqrt(np.maximum(2 * (t * x - C(t)), 0))
        u = t * np.sqrt(c2)
        upper = ndtr(-w) + norm.pdf(w) * (1 / u - 1 / w)
    near0 = abs(t) < 2e-3
    upper[near0] = .5 - g[0] / (6 * np.sqrt(2 * np.pi))     # limit at the mean, Eq. 44
    return t, x, dens / const, upper, const


def q_sp(g, alpha, J=4):
    """Quantiles from the Lugannani-Rice tail probability with J cumulants (NaN: beyond the attained range)."""
    t, x, _, upper, _ = sp_curve(g, J)
    pos, neg = t > 2e-3, t < -2e-3
    up = np.interp(alpha, upper[pos][::-1], x[pos][::-1], left=np.nan, right=np.nan)
    lower = 1 - upper[neg]
    lo = np.interp(alpha, lower, x[neg], left=np.nan, right=np.nan)
    return up, lo


# name: function (g, alpha) -> (upper, lower) standardized quantiles
METHODS = {
    "Normal": lambda g, a: q_normal(a),
    "PAN4": lambda g, a: q_pan(g, a, 4)[:2],
    "PAN6": lambda g, a: q_pan(g, a, 6)[:2],
    "CF": q_cf,
    "JSU": q_jsu,
    "SP4": lambda g, a: q_sp(g, a, 4),
    "SP6": lambda g, a: q_sp(g, a, 6),
}


# ----------------------------------------------------------------------------- simulation
def sim_canonical(p, v, lam_i, beta_i, sig2, theta2, R, rng):
    """Exact draws of a canonical oAUORRE coordinate using only (lambda_i, beta_i, sigma^2, theta_2):
    sum_{j!=i} lambda_j b_j^2 / sigma^2 ~ noncentral chi^2_{p-1}(theta_2)."""
    b = beta_i + rng.standard_normal(R) * np.sqrt(sig2 / lam_i)
    W = sig2 * (rng.noncentral_chisquare(p - 1, theta2, R) if theta2 > 0 else rng.chisquare(p - 1, R))
    s2 = sig2 * rng.chisquare(v, R) / v
    k = p * s2 / (lam_i * b ** 2 + W)
    g = (k / (lam_i + k)) ** 2
    return (1 - g) * b, g, k


def sim_fit(f, R, rng, batch=200_000):
    """Parametric bootstrap from the fitted canonical model: returns canonical and original coefficients."""
    out_c, out_o, gs = [], [], []
    for start in range(0, R, batch):
        m = min(batch, R - start)
        b = f.b + rng.standard_normal((m, f.p)) * np.sqrt(f.s2 / f.lam)
        s2 = f.s2 * rng.chisquare(f.v, m) / f.v
        k = (f.p * s2 / (b ** 2 @ f.lam))[:, None]
        g = (k / (k + f.lam)) ** 2
        bc = b * (1 - g)
        out_c.append(bc)
        out_o.append(bc @ f.Q.T)
        gs.append(g)
    return np.vstack(out_c), np.vstack(out_o), np.vstack(gs)


def tail_prob_error(sample_sorted, q_up, q_lo, alpha):
    """Actual tail probabilities at the approximate quantiles, from a sorted reference sample."""
    n = len(sample_sorted)
    p_up = 1 - np.searchsorted(sample_sorted, q_up, side="left") / n
    p_lo = np.searchsorted(sample_sorted, q_lo, side="right") / n
    return p_up, p_lo

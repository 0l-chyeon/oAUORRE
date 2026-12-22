"""Reproduce every table and figure of Section 6 of the paper.

Usage:  python reproduce.py [part ...]
Parts:  data         Tables 2-6 and 8, Figures 1-5
        controlled   Table 7, Figure 6
        grid         Figure 7
        sensitivity  Tables 9 and 10
        inference    Table 11
Without arguments all parts are run. Tables (CSV) and figures (PNG) are written to ./results.
"""
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde, kurtosis, norm, skew, spearmanr

import oauorre as C
from datasets import SOURCES, fit

OUT = Path(__file__).resolve().parent / "results"
ALPHA = np.array([.01, .025, .05, .10])
R_REF = 1_000_000          # reference simulation size
SEED = 20260713
plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "stix", "axes.grid": True,
                     "axes.axisbelow": True, "grid.alpha": .4, "legend.fontsize": 8,
                     "figure.constrained_layout.use": True})
COL = {"Normal": "k", "PAN4": "#d62728", "PAN6": "#ff9896", "CF": "#2ca02c", "JSU": "#9467bd",
       "SP4": "#1f77b4", "SP6": "#17becf"}


def save(fig, name):
    fig.savefig(OUT / name, dpi=200)
    plt.close(fig)


def write(df, name):
    df.to_csv(OUT / f"{name}.csv")


def method_quantiles(g):
    """Upper/lower standardized quantiles for all methods at ALPHA."""
    return {m: fn(g, ALPHA) for m, fn in C.METHODS.items()}


def batch_quantiles(x, nb=10):
    """Upper and lower ALPHA quantiles of x with batch-means standard errors."""
    qs = np.quantile(x, np.r_[1 - ALPHA, ALPHA])
    bq = np.array([np.quantile(b, np.r_[1 - ALPHA, ALPHA]) for b in np.array_split(x, nb)])
    se = bq.std(0, ddof=1) / np.sqrt(nb)
    k = len(ALPHA)
    return qs[:k], qs[k:], se[:k], se[k:]


# ============================================================================= real data: Tables 2-6 and 8, Figures 1-5
def part_data():
    rng = np.random.default_rng(SEED)
    fits = {n: fit(n) for n in SOURCES}
    canon, orig, shape_rows, canon_rows, sims = {}, {}, [], [], {}
    for name, f in fits.items():
        Kc, G = C.canonical_exact(f)
        Ko = C.aggregate(f.Q, Kc)
        canon[name], orig[name] = (Kc, G), Ko
        bc, bo, gs = C.sim_fit(f, R_REF, rng)
        sims[name] = (bc, bo, gs)
        sk_o, ku_o = skew(bo), kurtosis(bo)
        sk_c, ku_c = skew(bc), kurtosis(bc)
        th = f.theta()
        for j, var in enumerate(f.names):
            _, _, g = C.standardized(Ko[j])
            shape_rows.append(dict(dataset=name, variable=var, k=f.k, VIF=f.vif[j], gamma1=g[0], gamma2=g[1],
                                   gamma1_SIM=sk_o[j], gamma2_SIM=ku_o[j], minP4=C.pan_poly_min(g)))
        for i in range(f.p):
            _, _, g = C.standardized(Kc[i])
            canon_rows.append(dict(dataset=name, i=i + 1, lam=f.lam[i], theta=th[i], k=f.k,
                                   gbar=G[i, 0], gbar_SIM=gs[:, i].mean(), sd_g=np.sqrt(G[i, 1] - G[i, 0] ** 2),
                                   gamma1=g[0], gamma2=g[1], gamma1_SIM=sk_c[i], gamma2_SIM=ku_c[i],
                                   minP4=C.pan_poly_min(g), convex4=g[0] ** 2 < 2 * g[1],
                                   top_loading=f.names[np.argmax(abs(f.Q[:, i]))],
                                   loading=f.Q[np.argmax(abs(f.Q[:, i])), i]))
    shape = pd.DataFrame(shape_rows).set_index(["dataset", "variable"])
    canon_tab = pd.DataFrame(canon_rows).set_index(["dataset", "i"])
    write(shape, "table02_shape")
    write(canon_tab, "table08_exposure")
    # eigenvector loadings for interpretation
    for name in ["Manpower", "BodyFat"]:
        f = fits[name]
        write(pd.DataFrame(f.Q, f.names, [f"dir{i+1}" for i in range(f.p)]), f"table08_loadings_{name}")

    # ---------------- Table 3: accuracy of cumulant aggregation: 10 batches of 1e6 draws
    rows = []
    rngc = np.random.default_rng(SEED + 10)
    for name in ("Manpower", "BodyFat"):
        f = fits[name]
        stats = []
        for _ in range(10):
            _, bo, _ = C.sim_fit(f, 1_000_000, rngc)
            stats.append(np.c_[skew(bo), kurtosis(bo)])
        stats = np.array(stats)
        mean, se = stats.mean(0), stats.std(0, ddof=1) / np.sqrt(10)
        for j, var in enumerate(f.names):
            _, _, g = C.standardized(orig[name][j])
            rows.append(dict(dataset=name, variable=var, gamma1_CA=g[0], gamma1_SIM=mean[j, 0], se1=se[j, 0],
                             gamma2_CA=g[1], gamma2_SIM=mean[j, 1], se2=se[j, 1]))
    ca_tab = pd.DataFrame(rows).set_index(["dataset", "variable"])
    write(ca_tab, "table03_ca_accuracy")

    # ---------------- Table 4: moment validation (canonical exact, and CA for original coefficients)
    rows = []
    for name, f in fits.items():
        Kc, _ = canon[name]
        bc, bo, _ = sims[name]
        i = int(np.argmax(canon[name][1][:, 0]))                       # most exposed direction
        targets = [("canonical", f"dir{i+1}", C.raw_from_cumulants(Kc[i]), bc[:, i])]
        if name in ("Manpower", "Pollution"):
            for var in {"Manpower": ["Load", "Stay"], "Pollution": ["NOX", "DENS"]}[name]:
                j = f.names.get_loc(var)
                targets.append(("original (CA)", var, C.raw_from_cumulants(orig[name][j]), bo[:, j]))
        for kind, lab, mu, x in targets:
            for r in range(1, 5):
                xr = x ** r
                sim, se = xr.mean(), xr.std() / np.sqrt(len(x))
                rows.append(dict(dataset=name, kind=kind, coef=lab, r=r, exact=mu[r - 1], SIM=sim, SE=se,
                                 rel_err=(sim - mu[r - 1]) / abs(mu[r - 1]), z=(sim - mu[r - 1]) / se))
    t3 = pd.DataFrame(rows).set_index(["dataset", "kind", "coef", "r"])
    write(t3, "table04_moment_validation")

    # ---------------- Figure 2: convergence (Manpower, most exposed canonical direction)
    f = fits["Manpower"]
    i = int(np.argmax(canon["Manpower"][1][:, 0]))
    x = sims["Manpower"][0][:, i]
    mu = C.raw_from_cumulants(canon["Manpower"][0][i])
    Rs = np.unique(np.geomspace(1000, len(x), 60).astype(int))
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.0), sharex=True)
    for r, ax in zip(range(1, 5), axes):
        xr = x ** r
        cs, cs2 = np.cumsum(xr), np.cumsum(xr ** 2)
        m = cs[Rs - 1] / Rs
        sd = np.sqrt(cs2[Rs - 1] / Rs - m ** 2)
        scale = abs(mu[r - 1])
        ax.fill_between(Rs, -2 * sd / np.sqrt(Rs) / scale, 2 * sd / np.sqrt(Rs) / scale, color="0.85", label="±2 SE")
        ax.plot(Rs, (m - mu[r - 1]) / scale, color="#1f77b4", label="running estimate")
        ax.axhline(0, color="k", lw=.8)
        ax.set(xscale="log", title=fr"$\mu_{r}$", xlabel="R")
    axes[0].set_ylabel("relative error vs exact")
    axes[0].legend(loc="lower right")
    save(fig, "fig2_convergence.png")

    # ---------------- Table 5: quantiles, both tails, all methods
    sel = [("Manpower", "Load", "o"), ("Manpower", "BedDays", "o"), ("BodyFat", "Triceps", "o"),
           ("BodyFat", "Thigh", "o"), ("Manpower", None, "c"), ("BodyFat", None, "c")]
    rows, curves = [], {}
    for name, var, kind in sel:
        f = fits[name]
        if kind == "o":
            j = f.names.get_loc(var)
            K, x, lab = orig[name][j], sims[name][1][:, j], var
        else:
            j = int(np.argmax(canon[name][1][:, 0]))
            K, x, lab = canon[name][0][j], sims[name][0][:, j], f"dir{j+1}"
        m, sd, g = C.standardized(K)
        qu, ql, seu, sel_ = batch_quantiles(x)
        qm = method_quantiles(g)
        for tail, qs, ses in (("upper", qu, seu), ("lower", ql, sel_)):
            for a_i, a in enumerate(ALPHA):
                row = dict(dataset=name, coef=lab, kind=kind, tail=tail, alpha=a, SIM=qs[a_i], SE=ses[a_i])
                row["mean"] = m
                for meth, (zu, zl) in qm.items():
                    z = (zu if tail == "upper" else zl)[a_i]
                    row[meth] = m + sd * z
                    row[meth + "_rel"] = (m + sd * z - qs[a_i]) / abs(qs[a_i] - m)   # error relative to |q - mean|
                rows.append(row)
        curves[(name, lab)] = (K, x)
    t4 = pd.DataFrame(rows).set_index(["dataset", "coef", "tail", "alpha"])
    write(t4, "table05_quantiles")

    # ---------------- Table 6: bootstrap as a competing method + timing
    rows = []
    rngb = np.random.default_rng(99)
    for name, var in [("Manpower", "Load"), ("Manpower", "BedDays"), ("BodyFat", "Triceps"), ("BodyFat", "Thigh")]:
        f = fits[name]
        j = f.names.get_loc(var)
        ref = t4.xs((name, var), level=(0, 1))
        for Rb in (1000, 10000):
            qs, tt = [], []
            for rep in range(200):
                t0 = time.perf_counter()
                _, bo, _ = C.sim_fit(f, Rb, rngb)
                qs.append(np.quantile(bo[:, j], np.r_[1 - ALPHA, ALPHA]))
                tt.append(time.perf_counter() - t0)
            qs = np.array(qs)
            truth = np.r_[ref.loc["upper", "SIM"].values, ref.loc["lower", "SIM"].values]
            mean = ref["mean"].iloc[0]
            rel = (qs - truth) / abs(truth - mean)
            for k_, (tail, a) in enumerate([(t, a) for t in ("upper", "lower") for a in ALPHA]):
                rows.append(dict(dataset=name, coef=var, method=f"Boot R={Rb}", tail=tail, alpha=a,
                                 rel_bias=rel[:, k_].mean(), rel_rmse=np.sqrt((rel[:, k_] ** 2).mean()),
                                 seconds=np.median(tt)))
        t0 = time.perf_counter()
        for _ in range(20):
            Kc, _ = C.canonical_exact(f)
            g = C.standardized(C.aggregate(f.Q, Kc)[j])[2]
            C.q_pan(g, ALPHA, 4)
        tp = (time.perf_counter() - t0) / 20
        t0 = time.perf_counter()
        for _ in range(5):
            Kc, _ = C.canonical_exact(f)
            g = C.standardized(C.aggregate(f.Q, Kc)[j])[2]
            C.q_sp(g, ALPHA, 4)
        ts = (time.perf_counter() - t0) / 5
        for meth, sec in (("PAN4", tp), ("SP4", ts)):
            for tail in ("upper", "lower"):
                for a in ALPHA:
                    e = ref.loc[(tail, a), meth + "_rel"]
                    rows.append(dict(dataset=name, coef=var, method=meth, tail=tail, alpha=a,
                                     rel_bias=e, rel_rmse=abs(e), seconds=sec))
    tb = pd.DataFrame(rows).set_index(["dataset", "coef", "method", "tail", "alpha"])
    write(tb, "table06_bootstrap")

    # ---------------- Figure 1: SKD map (original coefficients; CA and simulation)
    fig, ax = plt.subplots(figsize=(6.6, 5))
    for name, marker, color in [("BodyFat", "o", "#9467bd"), ("Manpower", "^", "#1f77b4")]:
        s = shape.loc[name]
        ax.scatter(s.gamma1, s.gamma2, s=80, marker=marker, color=color, edgecolor="k", label=f"{name} (CA)")
        c = ca_tab.loc[name]
        ax.scatter(c.gamma1_SIM, c.gamma2_SIM, s=30, marker="x", color=color, label=f"{name} (simulation, $10^7$)")
        for j in s.index[np.hypot(s.gamma1, s.gamma2) > .5]:
            ax.annotate(j, s.loc[j, ["gamma1", "gamma2"]], xytext=(7, 5), textcoords="offset points", color=color)
    ax.scatter(0, 0, s=80, color="red", edgecolor="k", label="Normal (0, 0)")
    ax.set(xlabel=r"Skewness $\gamma_1$", ylabel=r"Excess kurtosis $\gamma_2$", xlim=(-.8, .85), ylim=(-.12, 1.6))
    ax.legend()
    save(fig, "fig1_skd.png")

    # ---------------- Figure 3: whole distribution
    def overlay(ax, K, x, grid, orders=(4,), pan=True):
        m, sd, g = C.standardized(K)
        z = (grid - m) / sd
        kde = gaussian_kde(x[:200_000])(grid)
        ax.fill_between(grid, kde, color="0.85", label="Simulation KDE")
        ax.plot(grid, norm.pdf(z) / sd, "k-.", lw=1.2, label="Normal")
        if pan:
            ax.plot(grid, C.pan_pdf(z, g, 4) / sd, "--", color=COL["PAN4"], label="PAN d=4")
        for J, st in zip(orders, [(0, (6, 3, 1, 3)), ":"]):
            _, xs, fs, _, _ = C.sp_curve(g, J, np.linspace(-6, 6, 4001))
            ax.plot(m + sd * xs, fs / sd, color=COL[f"SP{J}"], ls=st, label=f"Saddlepoint J={J}")
        ax.set_xlim(grid[0], grid[-1])
        return kde

    fig, axes = plt.subplots(1, 2, figsize=(10.6, 3.9))
    for ax, var in zip(axes, ["BedDays", "Load"]):
        K, x = curves[("Manpower", var)]
        lo, hi = np.percentile(x, [.1, 99.9])
        overlay(ax, K, x, np.linspace(lo - .25 * (hi - lo), hi + .25 * (hi - lo), 600))
        ax.set_xlabel(f"{var} (Manpower)")
    axes[0].legend()
    save(fig, "fig3_distribution.png")

    # ---------------- Figure 4: 1% tails, upper and lower
    fig, axes = plt.subplots(2, 2, figsize=(10.6, 7.2))
    for col, (name, var) in enumerate([("Manpower", "BedDays"), ("BodyFat", "Thigh")]):
        K, x = curves[(name, var)]
        for row, tail in enumerate(("upper", "lower")):
            ax = axes[row, col]
            if tail == "upper":
                lo, q, hi = np.quantile(x, [.982, .99, .99975])
            else:
                hi, q, lo = np.quantile(x, [.018, .01, .00025])
            a, b = min(lo, hi), max(lo, hi)
            grid = np.linspace(a - .08 * (b - a), b + .08 * (b - a), 400)
            kde = overlay(ax, K, x, grid, orders=(4, 6))
            ax.fill_between(grid, kde, where=(grid >= q) if tail == "upper" else (grid <= q), color="#9ecae1",
                            label="Simulated 1% tail")
            ax.axvline(q, color="dimgray", ls=":", label="SIM-Q")
            ax.set_ylim(0, 1.35 * np.interp(q, grid, kde))
            ax.set_xlabel(f"{var} ({name}), {tail} tail")
    axes[0, 0].legend(fontsize=7)
    save(fig, "fig4_tails.png")

    # ---------------- Figure 5: truncation convergence of the moment series
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.4))
    trunc_rows = []
    for ax, name in zip(axes, ["Manpower", "BodyFat"]):
        f = fits[name]
        i = int(np.argmax(canon[name][1][:, 0]))
        th2 = f.theta2(i)
        sdP = np.sqrt(th2 / 2)
        d = f.theta() ** 2 / 2
        N3 = int(5 * np.ceil(3 * np.sqrt(d.sum() - d[f.k / (f.lam + f.k) >= .05].min()) / 5))   # about 3 s.d.
        ref = C.exact_moments(f.p, f.v, f.lam[i], f.b[i], f.s2, th2, 6, 400)[0]
        Ns = np.unique(np.r_[np.arange(2, 30, 2), np.arange(30, 201, 10), N3])
        Ns = Ns[Ns <= 10 * sdP]
        errs = []
        for N in Ns:
            mu = C.exact_moments(f.p, f.v, f.lam[i], f.b[i], f.s2, th2, 6, int(N))[0]
            e = np.max(abs(mu[1:5] / ref[1:5] - 1))
            errs.append(e)
            trunc_rows.append(dict(dataset=name, dir=i + 1, N=N, N_in_sd=N / sdP, max_rel_err_mu1to4=e))
        ax.semilogy(Ns / sdP, np.maximum(errs, 1e-16), "o-", ms=3)
        ax.axvline(N3 / sdP, color="#d62728", ls="--", label=f"original N={N3}")
        ax.axvline(6, color="k", ls=":", label="6 Poisson s.d. (revised)")
        ax.set(xlabel="window half-width N / Poisson s.d.", ylabel=r"max relative error, $\mu_1..\mu_4$",
               title=f"{name}, direction {i+1}")
        ax.legend()
    write(pd.DataFrame(trunc_rows).set_index(["dataset", "N"]), "fig5_truncation")
    save(fig, "fig5_truncation.png")
    return fits, canon, orig, t4


# ============================================================================= grid study: Figure 7
def part_grid():
    rows = []
    for p in (3, 5, 10):
        for lam in (0.01, 0.1, 1.0):
            for th in (0.5, 1, 2, 4):
                for th2 in (5, 20, 100, 500):
                    for v in (8, 30):
                        beta = th * np.sqrt(1 / lam)
                        mu, Eg, Eg2 = C.exact_moments(p, v, lam, beta, 1.0, th2, 4)
                        g = C.standardized(C.cumulants_from_moments(mu))[2]
                        rows.append(dict(p=p, lam=lam, theta=th, theta2=th2, nu=v, gbar=Eg, var_g=Eg2 - Eg ** 2,
                                         gamma1=g[0], gamma2=g[1], cond=Eg * (1 + th ** 2) ** 4))
    df = pd.DataFrame(rows)
    write(df.set_index(["p", "lam", "theta", "theta2", "nu"]), "fig7_grid")
    rho = {c: spearmanr(df[c], df.gamma2)[0] for c in ("gbar", "var_g", "cond")}
    pd.Series(rho).to_csv(OUT / "fig7_spearman.csv")
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.9))
    sc = axes[0].scatter(df.gamma1, df.gamma2, c=df.gbar, cmap="viridis", s=14)
    axes[0].scatter(0, 0, s=80, color="red", edgecolor="k", zorder=3)
    fig.colorbar(sc, ax=axes[0], label=r"$\bar g_i$")
    axes[0].set(xlabel=r"$\gamma_1$", ylabel=r"$\gamma_2$", title="SKD map over the grid")
    for th, mk in zip((0.5, 1, 2, 4), "os^D"):
        d = df[df.theta == th]
        axes[1].scatter(d.gbar, d.gamma2, s=14, marker=mk, label=fr"$\theta_i={th}$")
    axes[1].set(xlabel=r"$\bar g_i$", ylabel=r"$\gamma_2$", title=r"$\gamma_2$ against exposure")
    axes[1].legend()
    sc = axes[2].scatter(df.gbar, np.sqrt(df.var_g), c=df.gamma2, cmap="magma", s=14)
    fig.colorbar(sc, ax=axes[2], label=r"$\gamma_2$")
    axes[2].set(xlabel=r"$\bar g_i$", ylabel=r"sd$(g_i)$", title="Dispersion of the shrinkage factor")
    save(fig, "fig7_grid.png")
    return df


# ============================================================================= controlled study: Table 7, Figure 6
def controlled_designs():
    for p in (3, 10):
        others = np.array([10.0, 5.0]) if p == 3 else np.geomspace(10, 1, 9)
        for lam_t in (0.1, 0.01):
            for label, c in (("Strong", 4.0), ("Moderate", 1.0), ("Weak", 0.5), ("Very weak", 0.25)):
                for v in (8, 50):
                    yield p, others, lam_t, label, c, v


def part_controlled():
    rng = np.random.default_rng(SEED)
    rows = []
    for p, others, lam_t, label, c, v in controlled_designs():
        theta2 = c ** 2 * others.sum()
        beta = c
        mu, Eg, Eg2 = C.exact_moments(p, v, lam_t, beta, 1.0, theta2, 6)
        K = C.cumulants_from_moments(mu)
        m, sd, g = C.standardized(K)
        x, gs, ks = C.sim_canonical(p, v, lam_t, beta, 1.0, theta2, R_REF, rng)
        xs = np.sort(x)
        row = dict(p=p, lam=lam_t, signal=label, nu=v, gbar=Eg, Ek=ks.mean(), gamma1=g[0], gamma2=g[1],
                   minP4=C.pan_poly_min(g), convex4=g[0] ** 2 < 2 * g[1])
        for meth, (zu, zl) in method_quantiles(g).items():
            pu, pl = C.tail_prob_error(xs, m + sd * zu, m + sd * zl, ALPHA)
            pu, pl = np.where(np.isnan(zu), np.nan, pu), np.where(np.isnan(zl), np.nan, pl)   # method failed
            for a_i, a in enumerate(ALPHA):
                row[f"{meth}_up{a}"] = pu[a_i]
                row[f"{meth}_lo{a}"] = pl[a_i]
        rows.append(row)
        print("controlled", p, lam_t, label, v, f"gbar={Eg:.3f} g2={g[1]:.2f}", flush=True)
    df = pd.DataFrame(rows).set_index(["p", "lam", "signal", "nu"])
    write(df, "table07_controlled")
    # summary: mean relative absolute tail-probability error (two tails) at 1% and 5%
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 3.9), sharey=True)
    for ax, a in zip(axes, (0.01, 0.05)):
        for meth in C.METHODS:
            err = (abs(df[f"{meth}_up{a}"] - a) + abs(df[f"{meth}_lo{a}"] - a)) / (2 * a)
            ax.scatter(df.gbar, err, s=16, color=COL[meth], label=meth)
        ax.set(xlabel=r"$\bar g_i$", title=fr"two-tail mean relative error of tail probability, $\alpha={a}$")
    axes[0].set(ylabel="relative error", yscale="log")
    axes[0].legend(ncol=2)
    save(fig, "fig6_controlled_errors.png")
    return df


# ============================================================================= sensitivity: Tables 9 and 10
def part_sensitivity(fits=None):
    fits = fits or {n: fit(n) for n in ("Manpower", "BodyFat")}
    rows = []
    for name in ("Manpower", "BodyFat"):
        f = fits[name]
        Kc, G = C.canonical_exact(f)
        i = int(np.argmax(G[:, 0]))
        th = f.theta()[i]
        th2 = f.theta2(i)
        sd_th2 = np.sqrt(2 * (f.p - 1) + 4 * th2)
        settings = {"plug-in": (th, th2),
                    "bias-adjusted": (np.sign(th) * np.sqrt(max(th ** 2 - 1, 0)), max(th2 - (f.p - 1), 0)),
                    "theta_i - 1.96": (th - 1.96, th2), "theta_i + 1.96": (th + 1.96, th2),
                    "theta_2 - 1.96 sd": (th, max(th2 - 1.96 * sd_th2, 0)), "theta_2 + 1.96 sd": (th, th2 + 1.96 * sd_th2)}
        for lab, (t_i, t_2) in settings.items():
            beta = t_i * np.sqrt(f.s2 / f.lam[i])
            mu, Eg, _ = C.exact_moments(f.p, f.v, f.lam[i], beta, f.s2, t_2, 4)
            m, sd, g = C.standardized(C.cumulants_from_moments(mu))
            zu, zl = C.q_sp(g, np.array([.01, .05]), 4)
            rows.append(dict(dataset=name, dir=i + 1, setting=lab, theta_i=t_i, theta_2=t_2, gbar=Eg,
                             gamma1=g[0], gamma2=g[1], z_up01=zu[0], z_up05=zu[1], z_lo01=zl[0], z_lo05=zl[1]))
    sens = pd.DataFrame(rows).set_index(["dataset", "setting"])
    write(sens, "table09_sensitivity")

    # ------- misspecification: non-Gaussian / heteroscedastic errors, fixed fitted design
    rng = np.random.default_rng(SEED + 1)
    rows = []
    for name, var in (("Manpower", "Load"), ("BodyFat", "Thigh")):
        f = fits[name]
        Kc, G = C.canonical_exact(f)
        j = f.names.get_loc(var)
        i = int(np.argmax(G[:, 0]))
        targets = {var: C.aggregate(f.Q, Kc)[j], f"dir{i+1}": Kc[i]}
        n = f.X.shape[0]
        mean = f.X @ f.b
        h = np.exp(0.5 * (mean - mean.mean()) / mean.std())
        h /= np.sqrt((h ** 2).mean())
        laws = {
            "Gaussian": lambda m: rng.standard_normal((m, n)),
            "t5": lambda m: rng.standard_t(5, (m, n)) * np.sqrt(3 / 5),
            "skewed chi2(4)": lambda m: (rng.chisquare(4, (m, n)) - 4) / np.sqrt(8),
            "heteroscedastic": lambda m: rng.standard_normal((m, n)) * h,
        }
        for law, gen in laws.items():
            ys = []
            for _ in range(4):
                e = gen(100_000) * np.sqrt(f.s2)
                y = mean + e
                y -= y.mean(1, keepdims=True)
                b = y @ f.X / f.lam
                s2 = ((y - b @ f.X.T) ** 2).sum(1) / f.v
                k = (f.p * s2 / (b ** 2 @ f.lam))[:, None]
                bc = b * (1 - (k / (k + f.lam)) ** 2)
                ys.append(np.c_[bc @ f.Q.T[:, j], bc[:, i]])
            ys = np.vstack(ys)
            for col, (lab, K) in enumerate(targets.items()):
                m, sd, g = C.standardized(K)
                x = ys[:, col]
                qt = np.quantile(x, [.99, .95, .05, .01])
                row = dict(dataset=name, coef=lab, law=law, gamma1_true=skew(x), gamma2_true=kurtosis(x))
                for meth in ("Normal", "PAN4", "SP4"):
                    zu, zl = C.METHODS[meth](g, np.array([.01, .05]))
                    qa = m + sd * np.r_[zu, zl[::-1]]
                    row[meth] = np.mean(abs(qa - qt) / abs(qt - x.mean()))
                rows.append(row)
    mis = pd.DataFrame(rows).set_index(["dataset", "coef", "law"])
    write(mis, "table10_misspecification")
    return sens, mis


# ============================================================================= inference: Table 11
def part_inference():
    rng = np.random.default_rng(SEED + 2)
    rows = []
    others = np.array([10.0, 5.0])
    p, lam = 3, 0.1
    M = 2000
    for label, c in (("Weak", 0.5), ("Very weak", 0.25)):
        for v in (8, 50):
            theta2 = c ** 2 * others.sum()
            mu, _, _ = C.exact_moments(p, v, lam, c, 1.0, theta2, 4)
            m0, sd0, g0 = C.standardized(C.cumulants_from_moments(mu))
            crit_oracle = {meth: (m0 + sd0 * np.r_[fn(g0, np.array([.025, .005]))[0]],
                                  m0 + sd0 * np.r_[fn(g0, np.array([.025, .005]))[1]])
                           for meth, fn in C.METHODS.items() if meth in ("Normal", "PAN4", "JSU", "SP4")}
            rej = {(kind, meth, a): 0 for kind in ("oracle", "plug-in") for meth in crit_oracle for a in (.05, .01)}
            fail = {key: 0 for key in rej}
            t0 = time.time()
            for _ in range(M):
                b_i = c + rng.standard_normal() * np.sqrt(1 / lam)
                bo = c + rng.standard_normal(2) * np.sqrt(1 / others)
                s2 = rng.chisquare(v) / v
                W = others @ bo ** 2
                k = p * s2 / (lam * b_i ** 2 + W)
                x = (1 - (k / (lam + k)) ** 2) * b_i
                th2_hat = max(W / s2 - (p - 1), 0)
                mu, _, _ = C.exact_moments(p, v, lam, c, s2, th2_hat, 4)
                m1, sd1, g1 = C.standardized(C.cumulants_from_moments(mu))
                for meth, fn in C.METHODS.items():
                    if meth not in crit_oracle:
                        continue
                    zu, zl = fn(g1, np.array([.025, .005]))
                    for kind, (up, lo) in (("oracle", crit_oracle[meth]), ("plug-in", (m1 + sd1 * zu, m1 + sd1 * zl))):
                        for a_i, a in enumerate((.05, .01)):
                            if np.isnan(up[a_i]) or np.isnan(lo[a_i]):
                                fail[(kind, meth, a)] += 1
                            else:
                                rej[(kind, meth, a)] += (x > up[a_i]) or (x < lo[a_i])
            for (kind, meth, a), cnt in rej.items():
                ok = M - fail[(kind, meth, a)]
                rows.append(dict(signal=label, nu=v, nuisance=kind, method=meth, alpha=a,
                                 size=cnt / ok if ok else np.nan, failed=fail[(kind, meth, a)] / M,
                                 mc_se=np.sqrt(a * (1 - a) / M), gamma2=g0[1], minP4=C.pan_poly_min(g0)))
            print("inference", label, v, f"{time.time()-t0:.0f}s", flush=True)
    inf = pd.DataFrame(rows).set_index(["signal", "nu", "nuisance", "method", "alpha"])
    write(inf, "table11_inference")
    return inf


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    parts = sys.argv[1:] or ["data", "grid", "controlled", "sensitivity", "inference"]
    fits = None
    for part in parts:
        t0 = time.time()
        if part == "data":
            fits = part_data()[0]
        elif part == "sensitivity":
            part_sensitivity(fits)
        else:
            globals()[f"part_{part}"]()
        print(f"[{part}] done in {time.time()-t0:.0f}s", flush=True)

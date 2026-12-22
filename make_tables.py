"""Turn results/*.csv into LaTeX table bodies (results/tex/*.tex) one file per table of the paper.

Run after reproduce.py (all parts)."""
from pathlib import Path

import numpy as np
import pandas as pd

RES = Path(__file__).resolve().parent / "results"
TEX = RES / "tex"
TEX.mkdir(exist_ok=True)
DATASETS = {"Longley": ["GNP", "UNEMP", "ARMED"], "Hald": ["X4", "X2", "X3", "X1"],
            "Manpower": ["Load", "BedDays", "AreaPop", "Xray", "Stay"], "Pollution": ["NOX", "DENS"],
            "BodyFat": ["Triceps", "Thigh", "Midarm"]}


def num(x, d=3):
    if pd.isna(x):
        return "--"
    s = f"{x:.{d}f}"
    return "0." + "0" * d if s in ("-0." + "0" * d,) else s


def sci(x, d=1):
    if pd.isna(x):
        return "--"
    if x == 0:
        return "0"
    e = int(np.floor(np.log10(abs(x))))
    if -2 <= e <= 3:
        return f"{x:.{max(d + 1 - e, 0) if e < 1 else d}f}" if e < 1 else f"{x:,.{d}f}"
    return f"${x / 10 ** e:.{d}f}\\times10^{{{e}}}$"


def pct(x, d=1):
    return "--" if pd.isna(x) else f"{100 * x:.{d}f}"


def write(name, lines):
    txt = "\n".join(lines) + "\n"
    for z in ("0.0", "0.00", "0.000"):
        txt = txt.replace(f"$-{z}$", f"${z}$")
    txt = txt.replace("\\mathbf{-0.0}", "\\mathbf{0.0}")
    txt = txt.replace("& t5 &", "& $t_5$ &").replace("skewed chi2(4)", "centred $\\chi^2_4$")
    (TEX / f"{name}.tex").write_text(txt)


# ---------------------------------------------------------------- Table 2: shape (original coefficients, CA)
t2 = pd.read_csv(RES / "table02_shape.csv", index_col=[0, 1])
lines = []
for ds, vars_ in DATASETS.items():
    k = t2.loc[ds, "k"].iloc[0]
    sub = t2.loc[ds].loc[vars_].sort_values("VIF", ascending=False)
    for n, (var, r) in enumerate(sub.iterrows()):
        head = f"\\multirow{{{len(sub)}}}{{*}}{{{ds} (${sci(k, 1).strip('$')}$)}}" if n == 0 else ""
        lines.append(f"{head} & {var} & {r.VIF:.2f} & ${num(r.gamma1)}$ & ${num(r.gamma2)}$ & {num(r.minP4, 2)} \\\\")
    lines.append("\\midrule")
write("table02", lines[:-1])

# ---------------------------------------------------------------- Table 3: CA accuracy
ca = pd.read_csv(RES / "table03_ca_accuracy.csv", index_col=[0, 1])
lines = []
for ds, vars_ in (("Manpower", ["Load", "BedDays", "Stay"]), ("BodyFat", ["Triceps", "Thigh", "Midarm"])):
    for n, var in enumerate(vars_):
        r = ca.loc[(ds, var)]
        head = f"\\multirow{{{len(vars_)}}}{{*}}{{{ds}}}" if n == 0 else ""
        lines.append(f"{head} & {var} & ${num(r.gamma1_CA)}$ & ${num(r.gamma1_SIM)}$ ({num(r.se1)}) & "
                     f"${num(r.gamma2_CA)}$ & ${num(r.gamma2_SIM)}$ ({num(r.se2)}) \\\\")
    lines.append("\\midrule")
write("table03", lines[:-1])

# ---------------------------------------------------------------- Table 4: moment validation
t3 = pd.read_csv(RES / "table04_moment_validation.csv", index_col=[0, 1, 2, 3])
lines = []
for (ds, kind, coef), g in t3.groupby(level=[0, 1, 2], sort=False):
    lab = f"direction {coef[3:]}" if kind == "canonical" else coef
    typ = "exact" if kind == "canonical" else "CA"
    rel = " & ".join(f"${pct(v, 2)}$" for v in g.rel_err)
    z = " & ".join(f"${v:.2f}$" for v in g.z)
    lines.append(f"{ds} & {lab} & {typ} & {rel} & {z} \\\\")
write("table04", lines)

# ---------------------------------------------------------------- Table 5: quantiles
t4 = pd.read_csv(RES / "table05_quantiles.csv", index_col=[0, 1, 2, 3])
meths = ["Normal", "PAN4", "CF", "JSU", "SP4", "SP6"]
lines = []
order = [("Manpower", "Load"), ("Manpower", "BedDays"), ("Manpower", "dir5"),
         ("BodyFat", "Triceps"), ("BodyFat", "Thigh"), ("BodyFat", "dir3")]
for ds, coef in order:
    lab = f"dir.~{coef[3:]}" if coef.startswith("dir") else coef
    rows = [(tail, a) for tail in ("upper", "lower") for a in (0.01, 0.05)]
    for n, (tail, a) in enumerate(rows):
        r = t4.loc[(ds, coef, tail, a)]
        head = f"\\multirow{{4}}{{*}}{{{lab}}}" if n == 0 else ""
        best = min(abs(r[m + "_rel"]) for m in meths if not pd.isna(r[m + "_rel"]))
        cells = []
        for m in meths:
            v = r[m + "_rel"]
            c = f"${pct(v)}$"
            cells.append(f"$\\mathbf{{{pct(v)}}}$" if abs(v) == best else c)
        sim = (f"{r.SIM:,.0f} ({r.SE:.0f})" if abs(r.SIM) >= 100 else f"{r.SIM:.3f} ({r.SE:.3f})").replace("-", "$-$")
        lines.append(f"{head} & {tail} & {int(round(100 * a))} & {sim} & " + " & ".join(cells) + " \\\\")
    lines.append("\\midrule" if coef != "dir3" or ds != "BodyFat" else "")
write("table05", [l for l in lines if l])

# ---------------------------------------------------------------- Table 6: bootstrap vs closed form
tb = pd.read_csv(RES / "table06_bootstrap.csv", index_col=[0, 1, 2, 3, 4])
agg = tb.groupby(level=[2, 0, 1]).rel_rmse.mean().unstack([1, 2])
secs = tb.groupby(level=2).seconds.mean()
lines = []
for m in ["Boot R=1000", "Boot R=10000", "PAN4", "SP4"]:
    lab = {"Boot R=1000": "Bootstrap, $R=10^3$", "Boot R=10000": "Bootstrap, $R=10^4$",
           "PAN4": "PAN ($d=4$)", "SP4": "Saddlepoint ($J=4$)"}[m]
    vals = " & ".join(pct(agg.loc[m, (ds, c)]) for ds, c in
                      [("Manpower", "Load"), ("Manpower", "BedDays"), ("BodyFat", "Triceps"), ("BodyFat", "Thigh")])
    lines.append(f"{lab} & {vals} & {1000 * secs[m]:.1f} \\\\")
write("table06", lines)

# ---------------------------------------------------------------- Table 7: controlled (p = 3)
t5 = pd.read_csv(RES / "table07_controlled.csv", index_col=[0, 1, 2, 3])
lines = []
for lam in (0.1, 0.01):
    sub = t5.loc[(3, lam)]
    for n, ((sig, nu), r) in enumerate(sub.iterrows()):
        head = f"\\multirow{{8}}{{*}}{{${lam}$}}" if n == 0 else ""
        errs = []
        vals = {}
        for m in ["Normal", "PAN4", "CF", "JSU", "SP4"]:
            e = (abs(r[f"{m}_up0.01"] - .01) + abs(r[f"{m}_lo0.01"] - .01)) / .02
            vals[m] = e
        best = min(v for v in vals.values() if not pd.isna(v))
        for m, e in vals.items():
            c = pct(e, 0)
            errs.append(f"\\textbf{{{c}}}" if e == best else c)
        lines.append(f"{head} & {sig} & {nu} & {r.gbar:.2f} & {r.Ek:.2f} & {r.gamma1:.2f} & {r.gamma2:.2f} & "
                     f"{r.minP4:.2f} & " + " & ".join(errs) + " \\\\")
    lines.append("\\midrule")
write("table07", lines[:-1])

# ---------------------------------------------------------------- Table 8: canonical exposure
t6 = pd.read_csv(RES / "table08_exposure.csv", index_col=[0, 1])
lines = []
for ds in ("Manpower", "BodyFat"):
    sub = t6.loc[ds]
    for n, (i, r) in enumerate(sub.iterrows()):
        head = f"\\multirow{{{len(sub)}}}{{*}}{{{ds}}}" if n == 0 else ""
        lines.append(f"{head} & {i} & {sci(r.lam, 3) if r.lam < .01 else f'{r.lam:.3g}'} & ${r.theta:.2f}$ & "
                     f"{sci(r.gbar, 1)} & {sci(r.sd_g, 1)} & ${num(r.gamma1)}$ & ${num(r.gamma2)}$ & "
                     f"{r.top_loading} (${r.loading:.2f}$) \\\\")
    lines.append("\\midrule")
write("table08", lines[:-1])

# ---------------------------------------------------------------- Table 9: sensitivity
ts = pd.read_csv(RES / "table09_sensitivity.csv", index_col=[0, 1])
lab = {"plug-in": "plug-in", "bias-adjusted": "bias-adjusted", "theta_i - 1.96": r"$\theta_i-1.96$",
       "theta_i + 1.96": r"$\theta_i+1.96$", "theta_2 - 1.96 sd": r"$\theta_2-1.96\,\mathrm{sd}$",
       "theta_2 + 1.96 sd": r"$\theta_2+1.96\,\mathrm{sd}$"}
lines = []
for ds in ("Manpower", "BodyFat"):
    sub = ts.loc[ds]
    for n, (s, r) in enumerate(sub.iterrows()):
        head = f"\\multirow{{{len(sub)}}}{{*}}{{{ds}, dir.~{int(r.dir)}}}" if n == 0 else ""
        lines.append(f"{head} & {lab[s]} & ${r.theta_i:.2f}$ & {r.theta_2:.1f} & {r.gbar:.3f} & ${num(r.gamma1)}$ & "
                     f"${num(r.gamma2)}$ & ${r.z_lo01:.2f}$ & ${r.z_up01:.2f}$ \\\\")
    lines.append("\\midrule")
write("table09", lines[:-1])

# ---------------------------------------------------------------- Table 10: misspecification
tm = pd.read_csv(RES / "table10_misspecification.csv", index_col=[0, 1, 2])
lines = []
for ds, coef in (("Manpower", "Load"), ("BodyFat", "Thigh")):
    sub = tm.loc[(ds, coef)]
    for n, (law, r) in enumerate(sub.iterrows()):
        head = f"\\multirow{{4}}{{*}}{{{ds} {coef}}}" if n == 0 else ""
        lines.append(f"{head} & {law} & ${num(r.gamma1_true)}$ & ${num(r.gamma2_true)}$ & {pct(r.Normal)} & "
                     f"{pct(r.PAN4)} & {pct(r.SP4)} \\\\")
    lines.append("\\midrule")
write("table10", lines[:-1])

# ---------------------------------------------------------------- Table 11: inference
ti = pd.read_csv(RES / "table11_inference.csv", index_col=[0, 1, 2, 3, 4])
lines = []
for sig in ("Weak", "Very weak"):
    for nu in (8, 50):
        for n, nuis in enumerate(("oracle", "plug-in")):
            g2 = ti.loc[(sig, nu, nuis)].gamma2.iloc[0]
            head = f"\\multirow{{2}}{{*}}{{{sig}}} & \\multirow{{2}}{{*}}{{{nu}}} & \\multirow{{2}}{{*}}{{{g2:.2f}}}" if n == 0 else " & & "
            cells = []
            for a in (0.05, 0.01):
                for m in ("Normal", "PAN4", "JSU", "SP4"):
                    r = ti.loc[(sig, nu, nuis, m, a)]
                    if r.failed > 0:
                        cells.append(f"{r['size']:.3f}$^\\dagger$" if not pd.isna(r["size"]) else "--")
                    else:
                        cells.append(f"{r['size']:.3f}")
            lines.append(f"{head} & {nuis} & " + " & ".join(cells) + " \\\\")
        lines.append("\\midrule")
write("table11", lines[:-1])
print("tables written:", sorted(p.name for p in TEX.iterdir()))

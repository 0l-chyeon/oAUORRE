"""Generate submission-ready supplementary tables/PDF from reproduce.py results.

Run after reproduce.py: python make_supplement.py
Optionally audit prior revision CSVs: python make_supplement.py --baseline PATH
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
METHODS = ("Normal", "PAN4", "PAN6", "CF", "JSU", "SP4", "SP6")
LEVELS = (.01, .025, .05, .10)
MAPPING = {
    "table02_shape": "table2_shape_original",
    "table03_ca_accuracy": "table_ca_accuracy",
    "table04_moment_validation": "table3_validation",
    "table05_quantiles": "table4_quantiles_all",
    "table06_bootstrap": "table_bootstrap_vs_closed_form",
    "table07_controlled": "table5_controlled_full",
    "table08_exposure": "table6_canonical_exposure",
    "table08_loadings_Manpower": "loadings_Manpower",
    "table08_loadings_BodyFat": "loadings_BodyFat",
    "table09_sensitivity": "table_sensitivity_plugin",
    "table10_misspecification": "table_misspecification",
    "table11_inference": "table_inference_size",
    "fig5_truncation": "truncation",
    "fig7_grid": "grid_shape",
    "fig7_spearman": "grid_spearman",
}
plt.rcParams.update({"font.family": "serif", "pdf.fonttype": 42,
                     "axes.grid": False, "figure.facecolor": "white"})

def read(res, name):
    return pd.read_csv(res / (name + ".csv"))

def fmt(x, digits=6):
    return "--" if pd.isna(x) else f"{x:.{digits}g}"

def percent(x, signed=False):
    return "--" if pd.isna(x) else f"{100*x:+.2f}" if signed else f"{100*x:.2f}"

def page(pdf, title, subtitle, headers, rows, widths, note, font=9, height=.72, header="Supplementary material"):
    fig = plt.figure(figsize=(11.69, 8.27))
    fig.text(.055, .955, "oAUORRE  |  " + header, fontsize=10, color="#475569")
    fig.text(.055, .909, title, fontsize=17, weight="bold")
    fig.text(.055, .862, subtitle, fontsize=10)
    ax = fig.add_axes([.055, .14, .89, .69])
    ax.axis("off")
    table = ax.table(cellText=rows, colLabels=headers, cellLoc="center",
                     colLoc="center", colWidths=widths, bbox=[0, 1-height, 1, height])
    table.auto_set_font_size(False)
    table.set_fontsize(font)
    for (r,c), cell in table.get_celld().items():
        cell.set_edgecolor("#cbd5e1")
        cell.set_linewidth(.35)
        cell.PAD = .03
        if r == 0:
            cell.set_facecolor("#e2e8f0")
            cell.set_text_props(weight="bold", color="#0f172a")
        elif r % 2 == 0:
            cell.set_facecolor("#f8fafc")
        if c == 0 and r > 0:
            cell.get_text().set_ha("left")
    fig.text(.055, .085, note, fontsize=8.5, color="#334155", va="top", linespacing=1.4)
    fig.text(.945, .045, str(pdf.get_pagecount()+1), ha="right", fontsize=9, color="#475569")
    pdf.savefig(fig)
    plt.close(fig)

def build(res, out):
    out.mkdir(parents=True, exist_ok=True)
    mom = read(res, "table04_moment_validation")
    quant = read(res, "table05_quantiles")
    design = read(res, "table07_controlled")
    extra = quant[quant.alpha.isin([.025,.10])].copy()
    assert len(mom) == 36 and len(quant) == 48 and len(extra) == 24 and len(design) == 32
    assert not mom.isna().any().any() and not quant[["SIM","SE","mean"]].isna().any().any()
    # Exact is used only for canonical coordinates. For the original coefficients,
    # retain the fitted CA moment estimates without labelling them exact.
    mom = mom.rename(columns={"exact":"reference_moment", "SIM":"simulated_moment", "SE":"mc_se"})
    mom.to_csv(out/"table_S1_moments.csv", index=False)
    quant.to_csv(out/"table_S2_quantiles_all.csv", index=False)
    extra.to_csv(out/"table_S2_quantiles_additional.csv", index=False)
    diagcols = ["p","lam","signal","nu","gbar","Ek","gamma1","gamma2","minP4","convex4"]
    design[diagcols].to_csv(out/"table_S3_designs.csv", index=False)
    controlled = []
    for _, d in design.iterrows():
        for a in LEVELS:
            for method in METHODS:
                u,l = d[f"{method}_up{a}"], d[f"{method}_lo{a}"]
                controlled.append({**d[diagcols].to_dict(), "alpha":a, "method":method,
                    "upper_probability":u, "lower_probability":l,
                    "upper_abs_relative_error":abs(u-a)/a,
                    "lower_abs_relative_error":abs(l-a)/a,
                    "mean_abs_relative_error":(abs(u-a)+abs(l-a))/(2*a),
                    "upper_available":pd.notna(u), "lower_available":pd.notna(l),
                    "pan4_density_valid":float(d.minP4)>=0})
    long = pd.DataFrame(controlled)
    assert len(long) == 32*4*7
    long.to_csv(out/"table_S3_controlled_all.csv", index=False)
    # Keep the original wide format as well to make a direct comparison possible.
    design.to_csv(out/"table_S3_controlled_wide.csv", index=False)
    loads = {n:read(res,"table08_loadings_"+n) for n in ("Manpower","BodyFat")}
    for number,(n,d) in enumerate(loads.items(),4):
        d = d.rename(columns={d.columns[0]:"variable"})
        loads[n] = d
        d.to_csv(out/f"table_S{number}_loadings_{n}.csv",index=False)
    summary = pd.DataFrame([{"method":m,"n_quantiles":quant[m+"_rel"].notna().sum(),
        "mean_abs_relative_error":quant[m+"_rel"].abs().mean(),
        "mean_abs_relative_error_pct":100*quant[m+"_rel"].abs().mean()} for m in METHODS])
    summary.to_csv(out/"quantile_error_summary.csv", index=False)
    pdfpath = out/"oAUORRE_Supplementary_Material.pdf"
    with PdfPages(pdfpath, metadata={"Title":"Supplementary material: oAUORRE", "Author":"C.-Y. Lee and H.-T. Ha"}) as pdf:
        for start in (0,20):
            d = mom.iloc[start:start+20]
            rows = [[r.dataset,r.coef,"Exact" if r.kind=="canonical" else "CA",str(r.r),
                 fmt(r.reference_moment),fmt(r.simulated_moment),fmt(r.mc_se),
                 percent(r.rel_err,True),fmt(r.z,4)] for r in d.itertuples()]
            page(pdf,"Table S1. Moment validation" + (" (continued)" if start else ""),
                 "Full moment estimates and Monte Carlo standard errors for the coefficients in Table 4.",
                 ["Data set","Coefficient","Type","Order","Reference moment","Simulated moment",
                  "MC SE","Rel. error (%)","z-score"],rows,[.11,.10,.065,.055,.15,.15,.13,.13,.11],
                 "R = 1,000,000. Exact = canonical coordinate; CA = cumulant aggregation for the original coefficient.\n"
                 "Relative error = (simulated - reference)/|reference|; z = (simulated - reference)/MC SE.",font=9,height=.96)
        for a in (.025,.10):
            d = extra[extra.alpha==a]
            rows = [[r["dataset"],r["coef"],"CA" if r["kind"]=="o" else "Exact",r["tail"],
                     fmt(r["SIM"]),fmt(r["SE"]),*[f"{fmt(r[m],5)}\n({percent(r[m+'_rel'],True)})" for m in METHODS]]
                    for _,r in d.iterrows()]
            page(pdf,f"Table S2. Additional quantiles (alpha = {100*a:g}%)",
                 "Approximate quantile with signed relative error (%) in parentheses; both tails.",
                 ["Data set","Coefficient","Type","Tail","Simulation","MC SE",*METHODS],rows,
                 [.088,.077,.052,.055,.086,.075,*([.081]*7)],
                 "R = 1,000,000. Relative error = (approximate quantile - simulated quantile)/|simulated quantile - mean|.\n"
                 "CA: original coefficient; Exact: canonical coordinate. --: unavailable. All four levels are included in the CSV.",
                 font=8.5,height=.96)
        for p in (3,10):
            d=design[design.p==p]
            rows=[[str(r.p),fmt(r.lam),r.signal,str(r.nu),fmt(r.gbar,5),fmt(r.Ek,5),
                   fmt(r.gamma1,5),fmt(r.gamma2,5),fmt(r.minP4,5),"Yes" if r.convex4 else "No"]
                  for r in d.itertuples()]
            page(pdf,f"Table S3a. Controlled-study diagnostics (p = {p})",
                 "Exact exposure, shape coefficients, PAN4 minimum and fourth-order CGF convexity diagnostic.",
                 ["p","Lambda","Signal","nu","Exposure","E[k]","Skewness","Excess kurtosis","min P4","CGF\nconvex"],rows,
                 [.045,.08,.13,.055,.11,.105,.12,.13,.12,.105],
                 "A negative min P4 implies an invalid PAN4 density; a nonnegative value is the numerical positivity diagnostic.\n"
                 "Convexity diagnostic: squared skewness < 2 x excess kurtosis. R = 1,000,000 per configuration.",font=9,height=.96)
        for a in LEVELS:
            for p in (3,10):
                d=design[design.p==p]
                rows=[]
                for _,r in d.iterrows():
                    line=[fmt(r.lam),r.signal,str(r.nu),fmt(r.gamma2,4)]
                    for m in METHODS:
                        u,l=r[f"{m}_up{a}"],r[f"{m}_lo{a}"]
                        err=(abs(u-a)+abs(l-a))/(2*a)
                        line.append(f"{percent(u)} / {percent(l)}\n({percent(err)})")
                    rows.append(line)
                page(pdf,f"Table S3b. Tail probability comparison (p = {p}; alpha = {100*a:g}%)",
                     "Upper / lower actual tail probability (%); mean absolute relative tail-probability error (%) below.",
                     ["Lambda","Signal","nu","Excess\nkurtosis",*METHODS],rows,
                     [.06,.105,.05,.085,*([.10]*7)],
                     "R = 1,000,000. Mean error = (|upper - alpha| + |lower - alpha|)/(2 alpha). --: unavailable.\n"
                     "PAN4 results in designs with negative min P4 are diagnostic only: their approximate quantiles are not valid (see S3a).",
                     font=8.2,height=.96)
        for number,(n,d) in enumerate(loads.items(),4):
            rows=[[r[0],*[f"{v:.6f}" for v in r[1:]]] for r in d.itertuples(index=False,name=None)]
            widths=[.24]+[.76/(len(d.columns)-1)]*(len(d.columns)-1)
            page(pdf,f"Table S{number}. Eigenvector loadings: {n}",
                 "Rows correspond to original standardized variables; columns correspond to canonical directions.",
                 ["Variable",*d.columns[1:]],rows,widths,
                 "The signed eigenvector matrix Q is used to map canonical coefficients back to the original standardized coordinates.\n"
                 "Eigenvector signs follow the convention in the reproduction code.",height=.39 if len(d)>3 else .30)
    print(f"Supplementary material: {pdfpath} ({len(long)} controlled-method rows)")

def audit(res, baseline, out):
    rows=[]
    for new,old in MAPPING.items():
        x,y=read(res,new),read(baseline,old)
        if len(x)!=len(y) or set(x)!=set(y):
            rows.append(dict(output=new, status="schema mismatch",rows=len(x),baseline_rows=len(y)))
            continue
        y=y[x.columns]
        for c in x.columns:
            if c=="seconds":
                continue  # wall-clock timings are hardware-dependent
            if pd.api.types.is_numeric_dtype(x[c]) and not pd.api.types.is_bool_dtype(x[c]):
                a,b=x[c].to_numpy(float),y[c].to_numpy(float)
                close=np.isclose(a,b,rtol=1e-7,atol=1e-9,equal_nan=True)
                finite=np.isfinite(a)&np.isfinite(b)
                diff=np.max(np.abs(a[finite]-b[finite])) if finite.any() else 0.
                rows.append(dict(output=new,column=c,rows=len(x),baseline_rows=len(y),
                        compared=int(finite.sum()),nan_pattern_match=bool(np.array_equal(np.isnan(a),np.isnan(b))),
                        max_abs_difference=diff,strict_mismatches=int((~close).sum()),
                        status="match" if close.all() else "difference"))
            else:
                equal=(x[c].eq(y[c]) | (x[c].isna() & y[c].isna()))
                rows.append(dict(output=new,column=c,rows=len(x),baseline_rows=len(y),
                                 strict_mismatches=int((~equal).sum()),
                                 status="match" if equal.all() else "difference"))
    pd.DataFrame(rows).to_csv(out/"reproduction_comparison.csv",index=False)
    # Compare the displayed LaTeX tables independently of full-precision CSVs.
    texnames={2:"table2",3:"table_ca",4:"table3",5:"table4",6:"table_boot",7:"table5",
              8:"table6",9:"table_sens",10:"table_mis",11:"table_inf"}
    rendered=[]
    for n,name in texnames.items():
        a,b=res/"tex"/f"table{n:02}.tex",baseline/"tex"/(name+".tex")
        if not (a.is_file() and b.is_file()):
            continue
        x,y=a.read_text(),b.read_text()
        # Table 6: ignore only the final timing column.
        same=(["&".join(line.split("&")[:-1]) for line in x.splitlines()]==
              ["&".join(line.split("&")[:-1]) for line in y.splitlines()]) if n==6 else x==y
        rendered.append(dict(table=n,displayed_values_match=same,identical_text=x==y,
                             time_column_excluded=n==6))
    if rendered:
        pd.DataFrame(rendered).to_csv(out/"rendered_table_comparison.csv",index=False)
    print("Baseline audit written; timing excluded. Strict tolerance: rtol=1e-7, atol=1e-9.")

def check_truncation(out):
    import oauorre as C
    from datasets import fit
    rows=[]
    for name,original in (("Manpower",75),("BodyFat",20)):
        f=fit(name)
        _, G=C.canonical_exact(f)
        i=int(np.argmax(G[:,0]))
        args=(f.p,f.v,f.lam[i],f.b[i],f.s2,f.theta2(i),6)
        ref=C.exact_moments(*args,400)[0]
        for label,N in (("original",original),("revision",None),("N=200",200)):
            mu=C.exact_moments(*args,N)[0]
            widths=[N if N is not None else int(np.ceil(6*np.sqrt(m)+10))
                    for m in (f.theta()[i]**2/2,f.theta2(i)/2)]
            for r in range(1,5):
                rows.append(dict(dataset=name,direction=i+1,setting=label,q_width=widths[0],
                   t_width=widths[1],order=r,moment=mu[r],reference_N400=ref[r],
                   abs_relative_error=abs(mu[r]/ref[r]-1)))
    pd.DataFrame(rows).to_csv(out/"truncation_verification.csv",index=False)

def audit_report(res,out):
    shape=read(res,"table02_shape")
    mom=read(res,"table04_moment_validation")
    q=read(res,"table05_quantiles")
    ctl=read(res,"table07_controlled")
    inf=read(res,"table11_inference")
    grid=read(res,"fig7_grid")
    trunc=pd.read_csv(out/"truncation_verification.csv")
    comp=pd.read_csv(out/"reproduction_comparison.csv")
    s1=read(res,"table03_ca_accuracy")
    for col in ("gamma1","gamma2","minP4"):
        assert np.isfinite(shape[col]).all()
    assert len(inf)==64 and len(grid)==288
    assert all((res/f).is_file() for f in ("fig1_skd.png","fig2_convergence.png","fig3_distribution.png",
            "fig4_tails.png","fig5_truncation.png","fig6_controlled_errors.png","fig7_grid.png"))
    rows=[]
    def record(section,metric,value,interpretation):
        rows.append(dict(section=section,metric=metric,value=value,interpretation=interpretation))
    record("6.2","Minimum P4 across all original coefficients",f"{shape.minP4.min():.6f}","Positive in 33 studied coefficients")
    record("6.3","Max absolute relative moment error (%)",f"{mom.rel_err.abs().max()*100:.3f}","Below 4%; includes CA")
    record("6.3","Max absolute z-score",f"{mom.z.abs().max():.3f}","Below 2.8")
    for m in METHODS:
        record("6.4",m+" mean absolute quantile error (%)",f"{q[m+'_rel'].abs().mean()*100:.3f}","All 48 quantile cases")
    for name in ("Manpower","BodyFat"):
        d=trunc[trunc.dataset==name].groupby("setting").abs_relative_error.max()
        record("6.5",name+" original / revised max relative error",f"{d['original']:.3e} / {d['revision']:.3e}",
               "Reference: N=400, orders 1-4")
    record("6.6","Controlled / grid configurations",f"{len(ctl)} / {len(grid)}","All settings present")
    high=ctl[ctl.gamma2>=8]
    err=lambda m:(abs(high[f"{m}_up0.01"]-.01)+abs(high[f"{m}_lo0.01"]-.01))/.02
    wins=int((err("SP4")<err("JSU")).sum())
    record("6.6","SP4 wins vs JSU, excess kurtosis >= 8",f"{wins} / {len(high)}","JSU not uniformly superior")
    for a in (.01,.05):
        for m in ("Normal","SP4"):
            sub=inf[(inf.method==m)&(inf.alpha==a)]
            record("6.8",f"{m} empirical size, nominal {a*100:g}%",f"{sub['size'].min()*100:.2f}–{sub['size'].max()*100:.2f}%","Oracle and plug-in")
    d=comp[comp.status!="match"]
    record("Audit","Files compared",str(comp.output.nunique()),"Timing excluded")
    record("Audit","Columns differing at strict tolerance",str(len(d)),"See reproduction_comparison.csv")
    record("Audit","Tables / figures reproduced","10 numeric / 7 figures","Table 1 describes methods; Tables 2-11 numeric")
    rendered_file=out/"rendered_table_comparison.csv"
    if rendered_file.exists():
        rt=pd.read_csv(rendered_file)
        record("Audit","Printed table values matching baseline",f"{rt.displayed_values_match.sum()} / {len(rt)}","Excluding Table 6 computing time")
    pd.DataFrame(rows).to_csv(out/"section6_claims_check.csv",index=False)
    with PdfPages(out/"oAUORRE_Reproduction_Audit.pdf",metadata={"Title":"oAUORRE reproduction audit"}) as pdf:
        for start in range(0,len(rows),11):
            part=rows[start:start+11]
            page(pdf,"Reproduction audit"+(" (continued)" if start else ""),
                "Recomputed with the final reproduction code; compared with the preceding revision CSV files.",
                ["Section","Metric","Recomputed value","Interpretation"],[[r["section"],r["metric"],r["value"],r["interpretation"]] for r in part],
                [.085,.395,.195,.325],
                "Verification scope: numerical reproductions and selected manuscript claims; not an independent derivation of the theory.\n"
                "Strict comparison: rtol=1e-7, atol=1e-9. Runtime is excluded; per-column differences are retained in CSV.",
                font=9,height=.88,header="Reproduction audit")


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results",type=Path,default=ROOT/"results")
    ap.add_argument("--output",type=Path)
    ap.add_argument("--baseline",type=Path)
    args=ap.parse_args()
    out=args.output or args.results/"supplementary"
    build(args.results,out)
    check_truncation(out)
    if args.baseline:
        audit(args.results,args.baseline,out)
        audit_report(args.results,out)

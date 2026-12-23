"""Reproduce the four second-round reviewer checks.

python3 additional_computing.py [hankel mc lr df] [--skip-full-lr]
Outputs are isolated from the first revision. The default run includes the
full LR table reproduction. See ADDITIONAL_COMPUTATIONS.md for methods and file names.
"""
import argparse
import json
import math
import os
import platform
import tempfile
import time
from decimal import Decimal as D, localcontext
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
from numpy.polynomial import Polynomial
from numpy.polynomial.hermite_e import herme2poly, poly2herme, hermeval
from scipy.special import ndtr
from scipy.stats import binom, norm

import oauorre as C
from datasets import SOURCES, fit, load

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results" / "revision2"
BASELINE = ROOT / "table_result"
SEED = 20260713
ALPHA = np.array([.01, .025, .05, .10])
PROBS = np.r_[1 - ALPHA, ALPHA]
PRIMARY = {"Manpower": ["Load", "BedDays"], "BodyFat": ["Triceps", "Thigh"]}
SIGNALS = [("Strong", 4.), ("Moderate", 1.), ("Weak", .5), ("Very weak", .25)]


def save(rows, name):
    target = OUT / (name + ".csv")
    target.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(target, index=False)
    return df

def designs():
    for p in (3, 10):
        others = np.array([10., 5.]) if p == 3 else np.geomspace(10, 1, 9)
        for lam in (.1, .01):
            for label, c in SIGNALS:
                for nu in (8, 50):
                    name = f"p{p}_lam{lam}_{label.replace(' ', '-')}_nu{nu}"
                    yield name, np.r_[others, lam], np.full(p, c), nu


def canonical_args(f, i):
    return f.p, f.v, f.lam[i], f.b[i], f.s2, f.theta2(i)


def controlled_args(lam, b, nu):
    return len(b), nu, lam[-1], b[-1], 1., float(lam[:-1] @ b[:-1]**2)


def all_cases():
    # All eight primary canonical coordinates, their four named original CA coefficients,
    # plus all 32 existing controlled target coordinates.
    cases = []
    for name in PRIMARY:
        f = fit(name)
        K,G=C.canonical_exact(f)
        for i,k in enumerate(K):
            cases.append(dict(case=f"{name}_dir{i+1}",kind="canonical",K=k,args=canonical_args(f,i)))
        Ko=C.aggregate(f.Q,K)
        for var in PRIMARY[name]:
            cases.append(dict(case=f"{name}_{var}",kind="original_CA",K=Ko[f.names.get_loc(var)],args=None))
    for name,lam,b,nu in designs():
        args=controlled_args(lam,b,nu)
        mu=C.exact_moments(*args)[0]
        cases.append(dict(case=name,kind="controlled_canonical",K=C.cumulants_from_moments(mu),args=args))
    return cases


def dsolve(A,b):
    """Decimal Gaussian elimination with partial pivoting, for the tiny Hankel systems."""
    a=[list(row)+[v] for row,v in zip(A,b)]
    n=len(a)
    for j in range(n):
        k=max(range(j,n),key=lambda i:abs(a[i][j]))
        if not a[k][j]: raise ArithmeticError("singular")
        a[j],a[k]=a[k],a[j]
        for i in range(j+1,n):
            fac=a[i][j]/a[j][j]
            for k in range(j,n+1): a[i][k]-=fac*a[j][k]
    x=[D(0)]*n
    for i in range(n-1,-1,-1):
        x[i]=(a[i][-1]-sum(a[i][j]*x[j] for j in range(i+1,n)))/a[i][i]
    return x


def normal_moments(m,s,n):
    out=[D(1),m]
    for r in range(2,n+1): out.append(m*out[-1]+(r-1)*s*s*out[-2])
    return out


def from_cumulants(k):
    out=[D(1)]
    for r in range(1,len(k)+1):
        out.append(sum(D(math.comb(r-1,j))*k[j]*out[r-1-j] for j in range(r)))
    return out


def dpow(x,n):
    return D(1) if n==0 else x**n


def raw_to_z(x,m,s):
    # Transform polynomial in X into polynomial in Z: X=m+s*Z.
    return np.array([float(sum(x[j]*D(math.comb(j,i))*dpow(m,j-i)*dpow(s,i)
                               for j in range(i,len(x)))) for i in range(len(x))])


def quantile_rows(x,case,kind,mean,baseline,R):
    # Continuous-distribution two-sided pointwise 95% order-statistic interval.
    assert np.isfinite(x).all(), f"nonfinite simulation values in {case}"
    n=len(x); xsort=np.sort(x); q=np.quantile(xsort,PROBS)
    L=binom.ppf(.025,n,PROBS).astype(int)
    U=binom.ppf(.975,n,PROBS).astype(int)+1
    low=np.where(L>=1,xsort[np.clip(L-1,0,n-1)],-np.inf)
    high=np.where(U<=n,xsort[np.clip(U-1,0,n-1)],np.inf)
    for nb in (10,20,50,100):
        if nb>n: continue
        bq=np.array([np.quantile(b,PROBS) for b in np.array_split(x,nb)])
        se=bq.std(axis=0,ddof=1)/np.sqrt(nb)
        for i,prob in enumerate(PROBS):
            tail="upper" if i<4 else "lower"
            a=ALPHA[i%4]; scale=abs(q[i]-mean)
            old=baseline.get((tail,a),np.nan)
            yield dict(case=case,kind=kind,R=R,batches=nb,min_batch_size=n//nb,tail=tail,alpha=a,
                       quantile=q[i],batch_se=se[i],relative_batch_se=se[i]/scale if scale else np.nan,
                       rank_ci_low=low[i],rank_ci_high=high[i],relative_rank_half_width=(high[i]-low[i])/(2*scale) if scale else np.nan,
                       rank_ci_implied_se=(high[i]-low[i])/(2*1.95996398454),rank_lower=L[i],rank_upper=U[i],
                       first_revision_quantile=old,difference_from_first_revision=q[i]-old)


def quantiles(R):
    rows=[]; rng=np.random.default_rng(SEED)
    oldfile=BASELINE/"table05_quantiles.csv"
    original=pd.read_csv(oldfile) if oldfile.exists() else pd.DataFrame(columns=["dataset","coef","tail","alpha","SIM"])
    for name in SOURCES:
        f=fit(name)
        bc,bo,_=C.sim_fit(f,R,rng) # preserve original RNG stream across ALL five datasets
        assert np.isfinite(bc).all() and np.isfinite(bo).all()
        if name not in PRIMARY: continue
        K,G=C.canonical_exact(f);Ko=C.aggregate(f.Q,K)
        i=int(np.argmax(G[:,0]))
        targets=[(var,bo[:,f.names.get_loc(var)],Ko[f.names.get_loc(var)][0],"original_CA_reference")
                 for var in PRIMARY[name]]
        targets.append((f"dir{i+1}",bc[:,i],K[i,0],"canonical"))
        for lab,x,m,kind in targets:
            old=original[(original.dataset==name)&(original.coef==lab)]
            baseline={(r.tail,r.alpha):r.SIM for r in old.itertuples()}
            rows.extend(quantile_rows(x,f"{name}_{lab}",kind,m,baseline,R))
    # Four deterministic controlled scenarios: range of signals and tail difficulty.
    keys={"p3_lam0.1_Strong_nu8","p3_lam0.1_Moderate_nu8","p3_lam0.01_Weak_nu8","p10_lam0.01_Very-weak_nu50"}
    rng=np.random.default_rng(SEED+207)
    for name,lam,b,nu in designs():
        if name not in keys:continue
        args=controlled_args(lam,b,nu)
        x,*_=C.sim_canonical(*args,R,rng)
        m=C.exact_moments(*args)[0][1]
        rows.extend(quantile_rows(x,name,"controlled_canonical",m,{},R))
    save(rows,"02_monte_carlo/quantile_batch_standard_errors_and_rank_confidence_intervals")
    print("Quantile precision:",len(rows),"rows",flush=True)


def cases8():
    # Use one common set of eight moments for all degrees, with the wider
    # N=400 reference window, to reduce truncation error in high-order inputs.
    cases=[]
    for name,vars in PRIMARY.items():
        f=fit(name); K,_=C.canonical_exact(f,R=8,N=400)
        Ko=C.aggregate(f.Q,K)
        for i,k in enumerate(K):
            cases.append((f"{name}_dir{i+1}","canonical",k))
        for var in vars:
            cases.append((f"{name}_{var}","original_CA",Ko[f.names.get_loc(var)]))
    for name,lam,b,nu in designs():
        args=controlled_args(lam,b,nu)
        mu=C.exact_moments(*args,R=8,N=400)[0]
        cases.append((name,"controlled_canonical",C.cumulants_from_moments(mu)))
    return cases


def hermite_from_moments(mz,d):
    # He_n(z)=n! sum_{j=0}^{floor(n/2)}(-1)^j z^(n-2j)/
    # (2^j j! (n-2j)!). E[He_n]/n! generalizes Lemma 2 to d=8.
    return np.array([float(sum(D((-1)**j)*mz[n-2*j]/
                    D(2**j*math.factorial(j)*math.factorial(n-2*j))
                    for j in range(n//2+1))) for n in range(d+1)])


def polynomial_metrics(coef,ref,z):
    if not np.isfinite(coef).all():return np.nan,np.nan,np.nan,np.nan,0
    P=Polynomial(coef)(z);P0=Polynomial(ref)(z)
    de=float(np.max(abs(norm.pdf(z)*(P-P0))))
    mp,mp0=float(P.min()),float(P0.min());qe=np.nan;nq=0
    if mp>=0 and mp0>=0:
        h=poly2herme(coef);h0=poly2herme(ref)
        F=ndtr(z)-norm.pdf(z)*hermeval(z,h[1:])
        F0=ndtr(z)-norm.pdf(z)*hermeval(z,h0[1:])
        if (abs(h[0]-1)<1e-8 and abs(h0[0]-1)<1e-8 and
            np.all(np.diff(F)>=-1e-13) and np.all(np.diff(F0)>=-1e-13)):
            q=np.interp(PROBS,F,z);q0=np.interp(PROBS,F0,z)
            qe=float(np.max(abs(q-q0)));nq=len(q)
    return de,mp,mp0,qe,nq


def hankel(cases):
    rows=[]; coeff=[]; inputrows=[]
    for name,kind,K in cases:
        m,s,g=C.standardized(K)
        assert np.isfinite(g).all() and s>0
        for d in (4,6,8):
            with localcontext() as ctx:
                # 100-digit solve avoids making an 80-digit precision claim for
                # the larger raw 9x9 matrix, whose conditioning may be extreme.
                ctx.prec=100
                md,sd=D(str(m)),D(str(s))
                mz=from_cumulants([D(0),D(1)]+[D(str(x)) for x in g[:d-2]])
                h=hermite_from_moments(mz,d);ref=herme2poly(h)
                if d<=6: np.testing.assert_allclose(h,C.pan_coeffs(g,d),rtol=1e-12,atol=1e-14)
                mx=[sum(D(math.comb(r,j))*dpow(md,r-j)*dpow(sd,j)*mz[j]
                        for j in range(r+1)) for r in range(d+1)]
                for basis,mm,ss,rhs in (("raw",md,sd,mx),("standardized",D(0),D(1),mz)):
                    nm=normal_moments(mm,ss,2*d)
                    Ad=[[nm[i+j] for j in range(d+1)] for i in range(d+1)]
                    A=np.array(Ad,float); b=np.array(rhs,float)
                    sv=np.linalg.svd(A,compute_uv=False)
                    cond=sv[0]/sv[-1] if sv[-1]>0 else np.inf
                    for method in ("float64","decimal100"):
                        resid=np.nan
                        try:
                            if method=="float64":
                                x=np.linalg.solve(A,b)
                                resid=np.linalg.norm(A@x-b)/(np.linalg.norm(A)*np.linalg.norm(x)+np.linalg.norm(b))
                                zcoef=raw_to_z([D(str(a)) for a in x],mm,ss)
                            else: zcoef=raw_to_z(dsolve(Ad,rhs),mm,ss)
                            err=np.linalg.norm(zcoef-ref)/np.linalg.norm(ref)
                            de,mp,mp0,qe,nq=polynomial_metrics(zcoef,ref,C.ZG)
                            status="ok" if np.isfinite(err) else "nonfinite"
                        except (ArithmeticError,ValueError,np.linalg.LinAlgError):
                            err=de=mp=mp0=qe=np.nan;nq=0;status="solve_failed";zcoef=np.full(d+1,np.nan)
                        rows.append(dict(case=name,kind=kind,degree=d,basis=basis,solver=method,
                                         cond2=cond,sigma_min=sv[-1],risk_flag=cond*np.finfo(float).eps>=1e-3,
                                         status=status,relative_poly_coef_error=err,backward_residual=resid,
                                         max_standardized_pdf_abs_error=de,minP_grid=mp,reference_minP_grid=mp0,
                                         max_standardized_quantile_abs_error=qe,quantiles_compared=nq))
                        for power in range(d+1):
                            coeff.append(dict(case=name,kind=kind,degree=d,basis=basis,solver=method,power=power,
                                              estimated_z_coef=zcoef[power],hermite_z_coef=ref[power]))
    df=save(rows,"01_hankel/hankel_degree_4_6_8_all_comparisons");save(coeff,"01_hankel/hankel_hermite_polynomial_coefficients")
    summary=df.groupby(["degree","basis","solver"]).agg(n=("case","size"),
        max_cond=("cond2","max"),max_relative_coef_error=("relative_poly_coef_error","max"),
        max_pdf_error=("max_standardized_pdf_abs_error","max"),
        risk_flags=("risk_flag","sum"),successful=("status",lambda x:(x=="ok").sum()))
    summary.to_csv(OUT/"01_hankel/hankel_conditioning_and_error_summary.csv")
    # All 132 raw float64 comparisons are visible in a 44-row wide table.
    raw=df[(df.basis=="raw")&(df.solver=="float64")]
    wide=raw.pivot(index=["kind","case"],columns="degree",values=["cond2","relative_poly_coef_error",
        "max_standardized_pdf_abs_error","max_standardized_quantile_abs_error"])
    wide.columns=[f"{metric}_degree{degree}" for metric,degree in wide.columns]
    wide.reset_index().to_csv(OUT/"01_hankel/hankel_hermite_raw_float64_case_comparison.csv",index=False)
    print(summary.to_string(),flush=True)
    # Check d=8 input moments separately against a second, wider fixed window;
    # this is a numerical sensitivity diagnostic, not a high-precision integral.
    for name,_,K in cases:
        if "_dir" in name:
            ds,idx=name.split("_dir");f=fit(ds);args=canonical_args(f,int(idx)-1)
        elif name.startswith("p"):
            args=next(controlled_args(l,b,v) for k,l,b,v in designs() if k==name)
        else:continue
        a=C.exact_moments(*args,R=8,N=400)[0]
        b=C.exact_moments(*args,R=8,N=500)[0]
        for i in range(1,9):
            inputrows.append(dict(case=name,order=i,N400=a[i],N500=b[i],abs_error=abs(a[i]-b[i]),
                                  relative_error=abs(a[i]-b[i])/abs(b[i]) if b[i]!=0 else np.nan))
    save(inputrows,"01_hankel/poisson_moment_input_sensitivity_N400_N500")


def mc():
    quantiles(1_000_000)
    q=pd.read_csv(OUT/"02_monte_carlo/quantile_batch_standard_errors_and_rank_confidence_intervals.csv")
    assert len(q)==320 and np.isfinite(q[["quantile","batch_se","rank_ci_low","rank_ci_high"]]).all().all()
    if q.first_revision_quantile.notna().any():
        assert q[q.batches==10].first_revision_quantile.notna().sum()==48
        np.testing.assert_allclose(q.dropna(subset=["first_revision_quantile"])["quantile"],
           q.dropna(subset=["first_revision_quantile"])["first_revision_quantile"],rtol=1e-12,atol=1e-9)
    q.groupby(["kind","batches","alpha"]).agg(n=("case","size"),median_relative_se=("relative_batch_se","median"),
        max_relative_se=("relative_batch_se","max"),max_rank_half_width=("relative_rank_half_width","max")).to_csv(OUT/"02_monte_carlo/quantile_precision_summary_by_case_type_batch_tail.csv")
    q.groupby("batches").agg(n=("case","size"),median_relative_se=("relative_batch_se","median"),
        max_relative_se=("relative_batch_se","max"),max_rank_half_width=("relative_rank_half_width","max")
        ).to_csv(OUT/"02_monte_carlo/quantile_precision_summary_by_batch.csv")


def stable_lr(g,J,t):
    # w=t*sqrt(A), zeta=t*sqrt(B); rationalize 1/zeta-1/w.
    # A=2 sum_{r>=2}(r-1)k_r*t^(r-2)/r!, B=K''.
    ks=np.r_[1.,g[:J-2]]
    A=sum(2*(r-1)*ks[r-2]*t**(r-2)/math.factorial(r) for r in range(2,J+1))
    BB=sum(ks[r-2]*t**(r-2)/math.factorial(r-2) for r in range(2,J+1))
    shift=sum((2*(r-1)/math.factorial(r)-1/math.factorial(r-2))*ks[r-2]*t**(r-3)
              for r in range(3,J+1))
    return ndtr(-t*np.sqrt(A))+norm.pdf(t*np.sqrt(A))*shift/(np.sqrt(A)*np.sqrt(BB)*(np.sqrt(A)+np.sqrt(BB)))


def lr():
    cases=all_cases()
    rows=[];effects=[]
    original=C.sp_curve
    for case in cases:
        _,sd,g=C.standardized(case["K"])
        for J in (4,6):
            t=np.array([-1e-4,-1e-6,0.,1e-6,1e-4])
            tt,x,d,up,_=original(g,J,t)
            lim=.5-g[0]/(6*np.sqrt(2*np.pi))
            assert np.any(tt==0)
            mean=up[tt==0][0];assert mean==lim
            for tv,xv,uv in zip(tt,x,up):
                val=stable_lr(g,J,tv)
                if tv==0: np.testing.assert_allclose(val,lim,rtol=0,atol=2e-15)
                rows.append(dict(case=case["case"],degree=J,t=tv,standardized_x=xv,
                                 production_upper=uv,independent_stable_LR=val,continuous_limit=lim,
                                 difference_from_limit=val-lim,old_lattice_at_mean=lim+1/(2*sd)))
            qu=C.q_sp(g,ALPHA,J)
            def altered(*args,**kwargs):
                t,x,d,u,c=original(*args,**kwargs);u=u.copy()
                u[np.abs(t)<.002]=np.nan # deliberately poison the corrected region
                return t,x,d,u,c
            try:
                C.sp_curve=altered
                qbad=C.q_sp(g,ALPHA,J)
            finally:C.sp_curve=original
            same=np.array_equal(np.asarray(qu),np.asarray(qbad),equal_nan=True)
            assert same
            effects.append(dict(case=case["case"],degree=J,tail_quantiles_unchanged_when_mean_patch_poisoned=same,
                                finite_quantiles=int(np.isfinite(qu).sum())))
    save(rows,"03_lugannani_rice/mean_limit_formula_verification");save(effects,"03_lugannani_rice/mean_region_quantile_invariance")
    # Recalculate Table 5 SP outputs directly from the existing fitted models
    # and compare with the first revision (all 48 entries for each SP method).
    base=pd.read_csv(BASELINE/"table05_quantiles.csv")
    comp=[]
    for name in PRIMARY:
        f=fit(name);K,G=C.canonical_exact(f);Ko=C.aggregate(f.Q,K)
        i=int(np.argmax(G[:,0]))
        targets=[(v,Ko[f.names.get_loc(v)]) for v in PRIMARY[name]]+[(f"dir{i+1}",K[i])]
        for lab,k in targets:
            m,s,g=C.standardized(k)
            for J in (4,6):
                up,lo=C.q_sp(g,ALPHA,J)
                for tail,arr in (("upper",up),("lower",lo)):
                    for a,z in zip(ALPHA,arr):
                        old=base[(base.dataset==name)&(base.coef==lab)&(base["tail"]==tail)&(base.alpha==a)][f"SP{J}"].iloc[0]
                        new=m+s*z
                        comp.append(dict(dataset=name,coef=lab,method=f"SP{J}",tail=tail,alpha=a,
                                         previous=old,recomputed=new,abs_diff=abs(new-old)))
    df=save(comp,"03_lugannani_rice/table05_saddlepoint_quantile_reproduction")
    assert np.array_equal(df.previous.isna(),df.recomputed.isna())
    np.testing.assert_allclose(df.previous,df.recomputed,rtol=1e-8,atol=1e-8,equal_nan=True)
    print("LR Table 5:",len(df),"entries, max absolute difference",df.abs_diff.max(),flush=True)


def df_audit():
    rows=[];mcrows=[]
    rng=np.random.default_rng(SEED+760)
    for name in SOURCES:
        x,y=load(name); f=fit(name);n,p=x.shape
        Z=(x.to_numpy(float)-x.to_numpy(float).mean(0))/x.to_numpy(float).std(0)
        D=np.c_[np.ones(n),Z];rank=np.linalg.matrix_rank(D)
        coeff=np.linalg.lstsq(D,y,rcond=None)[0]
        rss=float(np.sum((y-D@coeff)**2));v=n-rank
        assert rank==p+1 and f.v==v==n-p-1
        np.testing.assert_allclose(f.s2,rss/v,rtol=1e-8)
        np.testing.assert_allclose(f.Q@f.b,coeff[1:],rtol=1e-7,atol=1e-7)
        rows.append(dict(dataset=name,n=n,p=p,rank_with_intercept=rank,df_no_intercept=n-p,
                         df_expected=v,df_code=f.v,RSS_independent=rss,s2_code=f.s2,
                         s2_intercept_OLS=rss/v,s2_if_wrong_n_minus_p=rss/(n-p),pass_df=True))
        # Simulate Gaussian errors in original observation space; projection
        # residual squares should be chi-square with n-rank(D) df.
        U,_,_=np.linalg.svd(D,full_matrices=True);resbasis=U[:,rank:]
        R=200_000;e=rng.standard_normal((R,n))
        rss_draw=np.sum((e@resbasis)**2,axis=1)
        assert np.isfinite(rss_draw).all()
        mean=rss_draw.mean();var=rss_draw.var(ddof=1)
        mcrows.append(dict(dataset=name,R=R,df=v,empirical_mean=mean,theoretical_mean=v,
                           mean_MCSE=np.sqrt(2*v/R),mean_z=(mean-v)/np.sqrt(2*v/R),
                           empirical_variance=var,theoretical_variance=2*v))
    save(rows,"04_residual_df/residual_df_and_independent_ols_comparison");save(mcrows,"04_residual_df/residual_chi_square_monte_carlo_validation")
    print(pd.DataFrame(rows)[["dataset","n","p","df_expected","df_code"]].to_string(index=False),flush=True)


def full_lr():
    # Optional expensive rerun of additional original SP-dependent tables using the
    # actual production route. Save to an isolated directory.
    os.environ.setdefault("MPLCONFIGDIR",tempfile.gettempdir()+"/oauorre_mpl")
    import reproduce as R
    out=OUT/"03_lugannani_rice/recomputed_first_revision_tables";out.mkdir(parents=True,exist_ok=True)
    R.OUT=out
    R.part_controlled();R.part_sensitivity();R.part_inference()
    specs={"table07_controlled":lambda x:[c for c in x if c.startswith(("SP4_","SP6_"))],
           "table09_sensitivity":lambda x:[c for c in x if c.startswith("z_")],
           "table10_misspecification":lambda x:["SP4"],
           "table11_inference":lambda x:["size","failed"]}
    rows=[]
    for name,colsfn in specs.items():
        a=pd.read_csv(BASELINE/(name+".csv"));b=pd.read_csv(out/(name+".csv"))
        if name=="table11_inference":
            a=a[a.method=="SP4"].reset_index(drop=True);b=b[b.method=="SP4"].reset_index(drop=True)
        cols=colsfn(a.columns)
        for col in cols:
            x=a[col].to_numpy();y=b[col].to_numpy()
            assert np.array_equal(np.isnan(x),np.isnan(y))
            diff=np.abs(x-y);rows.append(dict(table=name,column=col,n=len(x),max_abs_diff=np.nanmax(diff) if np.isfinite(diff).any() else np.nan,
                                               allclose=np.allclose(x,y,rtol=1e-8,atol=1e-8,equal_nan=True)))
    result=save(rows,"03_lugannani_rice/tables07_09_10_11_saddlepoint_reproduction")
    assert result.allclose.all(), "first-revision SP table reproduction differs"

def plot_results(parts):
    os.environ.setdefault("MPLCONFIGDIR",tempfile.gettempdir()+"/oauorre_mpl")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd
    import numpy as np
    P=OUT
    if "hankel" in parts:
        h=pd.read_csv(P/"01_hankel/hankel_degree_4_6_8_all_comparisons.csv")
        fig,axes=plt.subplots(1,3,figsize=(14,4.3),sharey=True)
        for ax,d in zip(axes,(4,6,8)):
            for basis,c in [("raw","#bb5048"),("standardized","#286f94")]:
                a=h[(h.degree==d)&(h.basis==basis)&(h.solver=="float64")]
                ax.scatter(a.cond2,np.maximum(a.relative_poly_coef_error,1e-18),s=22,c=c,alpha=.7,label=basis)
            ax.set(xscale="log",yscale="log",xlabel="Estimated condition number",title=f"Degree {d}")
            ax.grid(alpha=.2);ax.legend()
        axes[0].set_ylabel("Relative coefficient error vs Hermite")
        fig.tight_layout();fig.savefig(P/"01_hankel/hankel_hermite_conditioning_by_degree.png",dpi=180);plt.close(fig)
    if "mc" in parts:
        q=pd.read_csv(P/"02_monte_carlo/quantile_batch_standard_errors_and_rank_confidence_intervals.csv")
        fig,axes=plt.subplots(1,2,figsize=(10,4))
        for ax,a in zip(axes,(.01,.05)):
            d=q[q.alpha==a]
            for b,z in d.groupby("batches"):ax.scatter(np.full(len(z),b),100*z.relative_batch_se,c="#286f94",s=17,alpha=.6)
            med=d.groupby("batches").relative_batch_se.median()
            ax.plot(med.index,100*med,"o-",c="#bb5048",label="Median")
            ax.set(xlabel="Batches",ylabel="Relative MC SE (%)",title=f"Tail probability {a:.0%}",xticks=[10,20,50,100]);ax.grid(alpha=.2);ax.legend()
        fig.tight_layout();fig.savefig(P/"02_monte_carlo/monte_carlo_quantile_precision_by_batch.png",dpi=180);plt.close(fig)



def main():
    global OUT, BASELINE
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("parts", nargs="*", choices=None)
    p.add_argument("--skip-full-lr", action="store_true", help="skip lengthy Tables 7,9,10,11 rerun")
    p.add_argument("--output", type=Path, default=OUT)
    p.add_argument("--baseline", type=Path, default=BASELINE)
    args = p.parse_args()
    OUT, BASELINE = args.output.resolve(), args.baseline.resolve()
    parts = args.parts or ["hankel", "mc", "lr", "df"]
    if set(parts) - {"hankel", "mc", "lr", "df"}:
        p.error("choose hankel, mc, lr, df")
    OUT.mkdir(parents=True, exist_ok=True)
    if "lr" in parts:
        required = ["table05_quantiles.csv"]
        if not args.skip_full_lr:
            required += ["table07_controlled.csv", "table09_sensitivity.csv",
                         "table10_misspecification.csv", "table11_inference.csv"]
        missing = [name for name in required if not (BASELINE / name).exists()]
        if missing:
            p.error(f"missing first-revision reference CSVs: {missing}; specify --baseline")
    import importlib.metadata
    meta = dict(seed=SEED, python=platform.python_version(), numpy=np.__version__,
                scipy=scipy.__version__, pandas=pd.__version__,
                matplotlib=importlib.metadata.version("matplotlib"),
                mc_R=1000000, df_R=200000, parts=parts,
                full_lr=("lr" in parts and not args.skip_full_lr))
    (OUT / "environment.json").write_text(json.dumps(meta, indent=2) + "\n")
    for part in parts:
        start = time.perf_counter()
        if part == "hankel":
            hankel(cases8())
        elif part == "mc":
            mc()
        elif part == "lr":
            lr()
            if not args.skip_full_lr:
                full_lr()
        else:
            df_audit()
        print(part, "complete", round(time.perf_counter()-start, 2), "s", flush=True)
    plot_results(parts)


if __name__ == "__main__":
    main()

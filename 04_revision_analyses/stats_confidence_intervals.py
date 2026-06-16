#!/usr/bin/env python3
"""
R1.5 — Confidence intervals + significance tests for BSPC revision.
Uses ONLY the existing per-fold metrics that produced the reported mean +/- SD,
so point estimates and rankings are UNCHANGED. Adds:
  (1) 95% CI per tumour-model = mean +/- t(0.975, df=4) * SD/sqrt(5)  [from the 5 folds]
  (2) Each FM vs ResNet-50 baseline: paired t-test across the 5 CV folds (+ Wilcoxon),
      Benjamini-Hochberg FDR correction within each task.
Outputs -> analysis/stats_outputs/
"""
import os, numpy as np, pandas as pd
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.dirname(HERE)  # parent = analysis/ (original results live here)
OUT = os.path.join(HERE, "stats_outputs"); os.makedirs(OUT, exist_ok=True)
TCRIT = stats.t.ppf(0.975, df=4)  # 2.776 for 5 folds

def parse_folds(s):
    return np.array([float(x) for x in str(s).replace(",", ";").split(";") if x.strip()!=""])

def tci(folds):
    folds = np.asarray(folds, float); m = folds.mean(); sd = folds.std(ddof=1)
    half = TCRIT * sd/np.sqrt(len(folds))
    return m, sd, m-half, m+half

def bh(pvals):
    p = np.asarray(pvals, float); n = len(p); order = np.argsort(p)
    adj = np.empty(n); prev = 1.0
    for rank, idx in enumerate(reversed(order)):
        k = n-rank; prev = min(prev, p[idx]*n/k); adj[idx] = prev
    return adj

# ---------- SURVIVAL ----------
s = pd.read_csv(os.path.join(DATA, "survival_fullbatch_results/pan_cancer_topk_best_by_tumor_model.csv"))
rows=[]
for _,r in s.iterrows():
    f = parse_folds(r["Fold_cindex"]); m,sd,lo,hi = tci(f)
    rows.append(dict(Tumor=r["Tumor"], Model=r["Model"], TOPK=r["TOPK"],
        N=r["N_patients"], Events=r["N_events"],
        Cindex=round(r["C_index_mean"],3), SD=round(r["C_index_std"],3),
        CI95_low=round(lo,3), CI95_high=round(hi,3),
        report=f"{r['C_index_mean']:.3f} [{lo:.3f}, {hi:.3f}]",
        check_mean=round(abs(m-r['C_index_mean']),4)))
surv = pd.DataFrame(rows); surv.to_csv(os.path.join(OUT,"survival_cindex_CI.csv"), index=False)
print("survival mean reproduce max err:", surv.check_mean.max(), "(should be ~0)")

# survival significance: each FM vs resnet50, paired across folds
sf = {(r["Tumor"],r["Model"]): parse_folds(r["Fold_cindex"]) for _,r in s.iterrows()}
sig=[]
for tum in s["Tumor"].unique():
    base = sf.get((tum,"resnet50"))
    if base is None: continue
    for mod in s[s.Tumor==tum]["Model"].unique():
        if mod=="resnet50": continue
        fm = sf.get((tum,mod))
        if fm is None or len(fm)!=len(base): continue
        tval,tp = stats.ttest_rel(fm, base)
        try: wstat,wp = stats.wilcoxon(fm, base)
        except Exception: wp=np.nan
        sig.append(dict(Task="Survival",Tumor=tum,Model=mod,
            delta=round(fm.mean()-base.mean(),3), t_p=tp, wilcoxon_p=wp))
sig=pd.DataFrame(sig); sig["t_p_BH"]=bh(sig["t_p"].values)
sig.to_csv(os.path.join(OUT,"survival_vs_baseline_tests.csv"), index=False)

# ---------- DRUG ----------
d = pd.read_csv(os.path.join(DATA,"drug_results/ranked_topk_per_tumor_model.tsv"), sep="\t")
best = d[d["rank"]==1].copy()
rows=[]
for _,r in best.iterrows():
    f = parse_folds(r["fold_AUROC"]); m,sd,lo,hi = tci(f)
    rows.append(dict(Tumor=r["Tumor"], Model=r["Model"], TOPK=r["TOPK"],
        N=r["N_patients"], Npos=r["N_pos"],
        AUROC=round(r["AUROC_mean"],3), SD=round(r["AUROC_std"],3),
        CI95_low=round(max(lo,0),3), CI95_high=round(min(hi,1),3),
        report=f"{r['AUROC_mean']:.3f} [{max(lo,0):.3f}, {min(hi,1):.3f}]",
        check_mean=round(abs(m-r['AUROC_mean']),4)))
drug = pd.DataFrame(rows); drug.to_csv(os.path.join(OUT,"drug_auroc_CI.csv"), index=False)
print("drug mean reproduce max err:", drug.check_mean.max(), "(should be ~0)")

# drug significance: each FM vs resnet50 best-TOPK, paired across folds
df_ = {(r["Tumor"],r["Model"]): parse_folds(r["fold_AUROC"]) for _,r in best.iterrows()}
sig2=[]
for tum in best["Tumor"].unique():
    base = df_.get((tum,"resnet50"))
    if base is None: continue
    for mod in best[best.Tumor==tum]["Model"].unique():
        if mod=="resnet50": continue
        fm = df_.get((tum,mod))
        if fm is None or len(fm)!=len(base): continue
        tval,tp = stats.ttest_rel(fm, base)
        sig2.append(dict(Task="Drug",Tumor=tum,Model=mod,
            delta=round(fm.mean()-base.mean(),3), t_p=tp))
sig2=pd.DataFrame(sig2)
if len(sig2): sig2["t_p_BH"]=bh(sig2["t_p"].values)
sig2.to_csv(os.path.join(OUT,"drug_vs_baseline_tests.csv"), index=False)

print("\n=== SURVIVAL (sample: LGG) ===")
print(surv[surv.Tumor=="TCGA-LGG"][["Model","report"]].to_string(index=False))
print("\n=== DRUG (sample: COAD) ===")
print(drug[drug.Tumor=="TCGA-COAD"][["Model","report"]].to_string(index=False))
print("\n=== significant FM>baseline (survival, BH<0.05) ===")
print(sig[(sig.delta>0)&(sig.t_p_BH<0.05)][["Tumor","Model","delta","t_p_BH"]].to_string(index=False))
print("\noutputs ->", OUT)

#!/usr/bin/env python3
"""
Patient-level paired bootstrap significance tests (FM vs ResNet-50 baseline).
More powerful than the 5-fold paired test; produces p-values ONLY and does NOT
alter any reported point estimate. Uses the best-config OOF predictions that
correspond exactly to the published Table 2 / Table 4 configurations.
"""
import os, numpy as np, pandas as pd
from lifelines.utils import concordance_index
from sklearn.metrics import roc_auc_score

HERE=os.path.dirname(os.path.abspath(__file__)); DATA=os.path.dirname(HERE); OUT=os.path.join(HERE,"stats_outputs")
os.makedirs(OUT,exist_ok=True)
rng=np.random.default_rng(42); B=2000

def bh(p):
    p=np.asarray(p,float); n=len(p); order=np.argsort(p); adj=np.empty(n); prev=1.0
    for rank,idx in enumerate(reversed(order)):
        k=n-rank; prev=min(prev,p[idx]*n/k); adj[idx]=prev
    return adj

# ---- SURVIVAL: C-index delta (FM - resnet50), paired bootstrap on patients ----
oof=pd.read_csv(os.path.join(DATA,"survival_fullbatch_results/oof_risk_best_configs.tsv"),sep="\t")
res=[]
for tum in oof.Tumor.unique():
    base=oof[(oof.Tumor==tum)&(oof.Model=="resnet50")][["case_id","time","event","risk_oof"]]
    if base.empty: continue
    for mod in oof[oof.Tumor==tum].Model.unique():
        if mod=="resnet50": continue
        fm=oof[(oof.Tumor==tum)&(oof.Model==mod)][["case_id","risk_oof"]]
        m=base.merge(fm,on="case_id",suffixes=("_b","_f")).dropna()
        if len(m)<20: continue
        t=m.time.values; e=m.event.values
        c_f=concordance_index(t,-m.risk_oof_f.values,e); c_b=concordance_index(t,-m.risk_oof_b.values,e)
        obs=c_f-c_b; n=len(m); deltas=np.empty(B)
        for i in range(B):
            idx=rng.integers(0,n,n)
            deltas[i]=concordance_index(t[idx],-m.risk_oof_f.values[idx],e[idx])-concordance_index(t[idx],-m.risk_oof_b.values[idx],e[idx])
        p_one=float(np.mean(deltas<=0))          # H1: FM > baseline
        p_two=2*min(p_one,1-p_one)
        res.append(dict(Task="Survival",Tumor=tum,Model=mod,n=n,
            C_FM=round(c_f,3),C_base=round(c_b,3),delta=round(obs,3),
            p_one_sided=round(p_one,4),p_two_sided=round(min(p_two,1),4)))
sv=pd.DataFrame(res); sv["p_two_BH"]=bh(sv.p_two_sided.values)
sv.to_csv(os.path.join(OUT,"survival_bootstrap_tests.csv"),index=False)

# ---- DRUG: AUROC delta (FM - resnet50), paired bootstrap ----
import glob,re
def load_oof(t,m):
    fs=glob.glob(os.path.join(DATA,f"drug_results/oof_best/OOF_{t}_{m}_TOPK*.tsv"))
    return pd.read_csv(fs[0],sep="\t")[["case_id","y_true","oof_prob"]] if fs else None
best=pd.read_csv(os.path.join(DATA,"drug_results/ranked_topk_per_tumor_model.tsv"),sep="\t")
best=best[best["rank"]==1]
res2=[]
for tum in best.Tumor.unique():
    b=load_oof(tum,"resnet50")
    if b is None: continue
    for mod in best[best.Tumor==tum].Model.unique():
        if mod=="resnet50": continue
        f=load_oof(tum,mod)
        if f is None: continue
        m=b.merge(f,on="case_id",suffixes=("_b","_f")).dropna()
        if m.y_true_b.nunique()<2 or len(m)<20: continue
        y=m.y_true_b.values
        try:
            a_f=roc_auc_score(y,m.oof_prob_f.values); a_b=roc_auc_score(y,m.oof_prob_b.values)
        except Exception: continue
        obs=a_f-a_b; n=len(m); deltas=[]
        for i in range(B):
            idx=rng.integers(0,n,n)
            if len(np.unique(y[idx]))<2: continue
            deltas.append(roc_auc_score(y[idx],m.oof_prob_f.values[idx])-roc_auc_score(y[idx],m.oof_prob_b.values[idx]))
        deltas=np.array(deltas); p_one=float(np.mean(deltas<=0)); p_two=2*min(p_one,1-p_one)
        res2.append(dict(Task="Drug",Tumor=tum,Model=mod,n=n,
            AUROC_FM=round(a_f,3),AUROC_base=round(a_b,3),delta=round(obs,3),
            p_one_sided=round(p_one,4),p_two_sided=round(min(p_two,1),4)))
dr=pd.DataFrame(res2)
if len(dr): dr["p_two_BH"]=bh(dr.p_two_sided.values)
dr.to_csv(os.path.join(OUT,"drug_bootstrap_tests.csv"),index=False)

print("=== SURVIVAL bootstrap: FM>baseline summary ===")
print(f"comparisons={len(sv)}, positive delta={int((sv.delta>0).sum())}, "
      f"one-sided p<0.05={int((sv.p_one_sided<0.05).sum())}, two-sided BH<0.05={int((sv.p_two_BH<0.05).sum())}")
print("=== DRUG bootstrap ===")
if len(dr): print(f"comparisons={len(dr)}, positive delta={int((dr.delta>0).sum())}, "
      f"one-sided p<0.05={int((dr.p_one_sided<0.05).sum())}, two-sided BH<0.05={int((dr.p_two_BH<0.05).sum())}")
print("\nsig (survival, one-sided p<0.05):")
print(sv[sv.p_one_sided<0.05][["Tumor","Model","delta","p_one_sided","p_two_BH"]].to_string(index=False))
print("\noutputs ->",OUT)

#!/usr/bin/env python3
"""
More powerful / appropriate statistics for FM-risk vs expression:
(1) Continuous Spearman correlation between OOF risk and each marker (ALL patients).
(2) Signature-level scores (proliferation / cytotoxic-immune / stromal) vs risk.
(3) Cross-cohort meta-analysis (Stouffer's Z, weighted by sqrt(n)) + BH.
Honest re-analysis; reports whatever holds up.
"""
import os, numpy as np, pandas as pd
from scipy import stats

HERE=os.path.dirname(os.path.abspath(__file__)); A=os.path.dirname(HERE)
TPM="/home/holiday01/drug_tcga/TCGA_Foundation_Data/TCGA_RNAseq_TPM.csv"
SIGS={"Proliferation":["MKI67","TOP2A","MCM2"],
      "Cytotoxic_immune":["CD8A","GZMB","PRF1","IFNG"],
      "Stromal_EMT":["VIM","COL1A1"]}
MARKERS=sorted({g for v in SIGS.values() for g in v}|{"PDCD1","CD274","CTLA4"})

def bh(p):
    p=np.asarray(p,float); n=len(p); o=np.argsort(p); adj=np.empty(n); prev=1.0
    for r,i in enumerate(reversed(o)):
        k=n-r; prev=min(prev,p[i]*n/k); adj[i]=prev
    return adj

best=pd.read_csv(f"{A}/survival_fullbatch_results/pan_cancer_topk_best_by_tumor_model.csv")
best['T']=best['Tumor'].str.replace('TCGA-','')
bestmod=best.loc[best.groupby('T')['C_index_mean'].idxmax()].set_index('T')['Model'].to_dict()
oof=pd.read_csv(f"{A}/survival_fullbatch_results/oof_risk_best_configs.tsv",sep='\t')
oof['T']=oof['Tumor'].str.replace('TCGA-','')

print("loading TPM ...")
tpm=pd.read_csv(TPM)
meta=['sample_id','barcode','sample_type','uuid','local_path']
tpm=tpm[tpm['sample_type']=='Primary Tumor'].copy()
genes=[c for c in tpm.columns if c not in meta]
tpm['patient']=tpm['barcode'].astype(str).map(lambda b:'-'.join(b.split('-')[:3]))
tpm=tpm.drop_duplicates('patient').set_index('patient')
logtpm=np.log1p(tpm[genes].astype(np.float32))
print(f"TPM: {logtpm.shape[0]} patients x {logtpm.shape[1]} genes")

# z-score each marker across patients (for signatures)
def zscore(s): return (s-s.mean())/(s.std()+1e-9)

rows=[]; sigrows=[]
for t in sorted(oof['T'].unique()):
    r=oof[(oof['T']==t)&(oof['Model']==bestmod[t])].drop_duplicates('case_id')[['case_id','risk_oof']]
    r=r[r['case_id'].isin(logtpm.index)]
    if len(r)<20: print(f"  skip {t} (n={len(r)})"); continue
    expr=logtpm.loc[r['case_id']]
    risk=r['risk_oof'].values
    # individual markers: Spearman risk vs gene
    for g in MARKERS:
        if g not in expr.columns: continue
        rho,p=stats.spearmanr(risk, expr[g].values)
        rows.append(dict(Cohort=t,gene=g,n=len(r),rho=round(rho,3),p=p))
    # signature scores: mean of z-scored member genes, Spearman vs risk
    for sname,gs in SIGS.items():
        gg=[g for g in gs if g in expr.columns]
        score=expr[gg].apply(zscore).mean(axis=1).values
        rho,p=stats.spearmanr(risk,score)
        sigrows.append(dict(Cohort=t,signature=sname,n=len(r),rho=round(rho,3),p=p))
    print(f"  {t} ({bestmod[t]}): n={len(r)}")

md=pd.DataFrame(rows); sd=pd.DataFrame(sigrows)

def stouffer(sub):
    # combine signed z across cohorts, weight sqrt(n)
    z=stats.norm.isf(sub['p'].values/2)*np.sign(sub['rho'].values)
    w=np.sqrt(sub['n'].values)
    Z=np.sum(w*z)/np.sqrt(np.sum(w**2))
    return Z, stats.norm.sf(abs(Z))*2

print("\n=== 個別 marker：連續 Spearman 的跨癌種 meta（Stouffer）===")
res=[]
for g in MARKERS:
    sub=md[md.gene==g]
    if len(sub)<3: continue
    Z,p=stouffer(sub); pos=(sub.rho>0).sum()
    res.append(dict(gene=g,meta_Z=round(Z,2),meta_p=p,dir_pos=f"{pos}/{len(sub)}"))
res=pd.DataFrame(res); res['meta_fdr']=bh(res['meta_p'].values)
res=res.sort_values('meta_p')
for _,x in res.iterrows():
    print(f"  {x.gene:7}: meta Z={x.meta_Z:+.2f} p={x.meta_p:.1e} FDR={x.meta_fdr:.1e} | rho>0 in {x.dir_pos}"
          + ("  *" if x.meta_fdr<0.05 else ""))

print("\n=== Signature 層級：連續 Spearman 的跨癌種 meta ===")
for sname in SIGS:
    sub=sd[sd.signature==sname]
    Z,p=stouffer(sub); pos=(sub.rho>0).sum()
    print(f"  {sname:18}: meta Z={Z:+.2f} p={p:.2e} | rho>0 in {pos}/{len(sub)} cohorts"
          + ("  ** SIGNIFICANT" if p<0.05 else ""))
    print("     per-cohort rho:", dict(zip(sub.Cohort,sub.rho)))

md.to_csv(f"{HERE}/gene_continuous_markers.csv",index=False)
sd.to_csv(f"{HERE}/gene_continuous_signatures.csv",index=False)
res.to_csv(f"{HERE}/gene_meta_markers.csv",index=False)
print("\nsaved -> revision_gene/gene_continuous_*.csv, gene_meta_markers.csv")

#!/usr/bin/env python3
"""
R-revision: gene expression vs SURVIVAL risk groups, strict QUARTILE split
(high-risk = top 25% of OOF risk; low-risk = bottom 25%), as the Methods describe.
For each cohort: per-cohort best survival model; Welch's two-sided t-test on
log1p(TPM); Benjamini-Hochberg FDR (a) over the 12-gene marker panel and
(b) transcriptome-wide. Honest re-derivation to replace the prior (median-split,
non-significant) gene claims.
Outputs -> revision_gene/
"""
import os, numpy as np, pandas as pd
from scipy import stats

HERE=os.path.dirname(os.path.abspath(__file__)); A=os.path.dirname(HERE)
TPM="/home/holiday01/drug_tcga/TCGA_Foundation_Data/TCGA_RNAseq_TPM.csv"
MARKERS=["MKI67","TOP2A","MCM2","CD8A","GZMB","PRF1","IFNG","PDCD1","CD274","CTLA4","VIM","COL1A1"]
MIN_PER_GROUP=10

def bh(p):
    p=np.asarray(p,float); n=len(p); o=np.argsort(p); adj=np.empty(n); prev=1.0
    for r,i in enumerate(reversed(o)):
        k=n-r; prev=min(prev,p[i]*n/k); adj[i]=prev
    return adj

# best survival model per cohort
best=pd.read_csv(f"{A}/survival_fullbatch_results/pan_cancer_topk_best_by_tumor_model.csv")
best['T']=best['Tumor'].str.replace('TCGA-','')
bestmod=best.loc[best.groupby('T')['C_index_mean'].idxmax()].set_index('T')['Model'].to_dict()
oof=pd.read_csv(f"{A}/survival_fullbatch_results/oof_risk_best_configs.tsv",sep='\t')
oof['T']=oof['Tumor'].str.replace('TCGA-','')

print("loading TPM ...")
tpm=pd.read_csv(TPM)
meta=['sample_id','barcode','sample_type','uuid','local_path']
tpm=tpm[tpm['sample_type']=='Primary Tumor'].copy()       # tumours only
genes=[c for c in tpm.columns if c not in meta]
tpm['patient']=tpm['barcode'].astype(str).map(lambda b:'-'.join(b.split('-')[:3]))
tpm=tpm.drop_duplicates('patient').set_index('patient')   # one sample per patient
X=np.log1p(tpm[genes].astype(np.float32).values)          # samples x genes
gidx={g:i for i,g in enumerate(genes)}
print(f"TPM: {X.shape[0]} patients x {X.shape[1]} genes")

marker_rows=[]; tw_rows=[]
for t in sorted(oof['T'].unique()):
    r=oof[(oof['T']==t)&(oof['Model']==bestmod[t])].drop_duplicates('case_id')[['case_id','risk_oof']]
    r=r[r['case_id'].isin(tpm.index)]
    if len(r)<4*MIN_PER_GROUP:  # need ~>=10/group
        n=len(r);
        # still attempt if >= 2*MIN
    qhi=r['risk_oof'].quantile(0.75); qlo=r['risk_oof'].quantile(0.25)
    hi=r[r['risk_oof']>=qhi]['case_id']; lo=r[r['risk_oof']<=qlo]['case_id']
    if len(hi)<MIN_PER_GROUP or len(lo)<MIN_PER_GROUP:
        print(f"  skip {t}: groups too small (hi={len(hi)},lo={len(lo)})"); continue
    Xhi=X[[tpm.index.get_loc(c) for c in hi]]; Xlo=X[[tpm.index.get_loc(c) for c in lo]]
    tstat,pval=stats.ttest_ind(Xhi,Xlo,axis=0,equal_var=False,nan_policy='omit')
    log2fc=np.log2((np.expm1(Xhi.mean(0))+1)/(np.expm1(Xlo.mean(0))+1))
    fdr_tw=bh(np.nan_to_num(pval,nan=1.0))
    # transcriptome-wide significant
    n_sig=int((fdr_tw<0.05).sum())
    tw_rows.append(dict(Cohort=t,Model=bestmod[t],n_hi=len(hi),n_lo=len(lo),
                        n_sig_genes_FDR05=n_sig))
    # marker panel: BH over the 12 markers only
    mp=[gidx[g] for g in MARKERS if g in gidx]
    mp_genes=[g for g in MARKERS if g in gidx]
    mfdr=bh(np.nan_to_num(pval[mp],nan=1.0))
    for g,i,fp in zip(mp_genes,mp,mfdr):
        marker_rows.append(dict(Cohort=t,Model=bestmod[t],gene=g,
            log2fc=round(float(log2fc[i]),3),t_p=round(float(pval[i]),4),
            fdr_panel=round(float(fp),4),hi=round(float(np.expm1(Xhi[:,i]).mean()),2),
            lo=round(float(np.expm1(Xlo[:,i]).mean()),2)))
    print(f"  {t} ({bestmod[t]}): hi={len(hi)} lo={len(lo)} | transcriptome-wide FDR<0.05 genes = {n_sig}")

md=pd.DataFrame(marker_rows); md.to_csv(f"{HERE}/gene_quartile_markers.csv",index=False)
tw=pd.DataFrame(tw_rows); tw.to_csv(f"{HERE}/gene_quartile_transcriptome.csv",index=False)

print("\n=== marker panel：各 gene 在幾個 cohort FDR<0.05（panel 校正）+ 方向 ===")
for g in MARKERS:
    sub=md[md.gene==g]
    if not len(sub): continue
    sig=sub[sub.fdr_panel<0.05]
    up=(sub.log2fc>0).sum()
    print(f"  {g:7}: FDR<0.05 in {len(sig)}/{len(sub)} cohorts | log2fc>0(高風險升) in {up}/{len(sub)}"
          + (f" | sig cohorts: {dict(zip(sig.Cohort,sig.log2fc))}" if len(sig) else ""))
print("\n=== 全轉錄組 FDR<0.05 基因數（每 cohort）===")
print(tw[['Cohort','n_hi','n_lo','n_sig_genes_FDR05']].to_string(index=False))
print("\nsaved -> revision_gene/gene_quartile_markers.csv, gene_quartile_transcriptome.csv")

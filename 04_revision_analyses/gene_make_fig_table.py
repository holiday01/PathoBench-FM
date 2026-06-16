#!/usr/bin/env python3
"""Generate new Fig 6 (signature/marker associations) + Supp Table S11 from the
   continuous + meta gene results."""
import os, numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE=os.path.dirname(os.path.abspath(__file__)); A=os.path.dirname(HERE)
sig=pd.read_csv(f"{HERE}/gene_continuous_signatures.csv")
meta=pd.read_csv(f"{HERE}/gene_meta_markers.csv")
FIGDIR=f"{A}/drug_results/figs_main"; os.makedirs(FIGDIR,exist_ok=True)

# meta Z per signature (recompute for annotation)
from scipy import stats
def stouffer(sub):
    z=stats.norm.isf(sub['p'].values/2)*np.sign(sub['rho'].values); w=np.sqrt(sub['n'].values)
    Z=np.sum(w*z)/np.sqrt(np.sum(w**2)); return Z, stats.norm.sf(abs(Z))*2
sig_meta={s:stouffer(sig[sig.signature==s]) for s in sig.signature.unique()}

fig,(ax1,ax2)=plt.subplots(1,2,figsize=(12,4.6),dpi=200)
# Panel A: per-cohort Spearman rho for 3 signatures
order=["Proliferation","Cytotoxic_immune","Stromal_EMT"]
labels={"Proliferation":"Proliferation\n(MKI67,TOP2A,MCM2)","Cytotoxic_immune":"Cytotoxic immune\n(CD8A,GZMB,PRF1,IFNG)","Stromal_EMT":"Stromal/EMT\n(VIM,COL1A1)"}
colors={"Proliferation":"#d62728","Cytotoxic_immune":"#1f77b4","Stromal_EMT":"#2ca02c"}
for i,s in enumerate(order):
    sub=sig[sig.signature==s]
    y=np.full(len(sub),i)+np.random.RandomState(0).uniform(-0.12,0.12,len(sub))
    ax1.scatter(sub.rho,y,s=40,color=colors[s],alpha=0.7,zorder=3)
    Z,p=sig_meta[s]; mrho=sub.rho.mean()
    ax1.plot([mrho,mrho],[i-0.25,i+0.25],color=colors[s],lw=3,zorder=4)
    star=" **" if p<0.05 else (" *" if p<0.1 else " (ns)")
    ax1.text(0.46,i,f"meta p={p:.3f}{star}",va="center",fontsize=9,fontweight="bold")
ax1.axvline(0,color="k",lw=0.8,ls="--")
ax1.set_yticks(range(len(order))); ax1.set_yticklabels([labels[s] for s in order],fontsize=9)
ax1.set_xlim(-0.5,0.65); ax1.set_xlabel("Spearman $\\rho$ (risk vs signature), per cohort")
ax1.set_title("(a) Signature association with FM risk (8 cohorts)",fontsize=10,fontweight="bold")
# Panel B: marker meta-Z
meta=meta.sort_values("meta_Z")
cols=["#2ca02c" if f<0.05 else "#999" for f in meta.meta_fdr]
ax2.barh(meta.gene,meta.meta_Z,color=cols)
ax2.axvline(0,color="k",lw=0.8)
for thr in [-1.96,1.96]: ax2.axvline(thr,color="r",lw=0.7,ls=":")
ax2.set_xlabel("Cross-cohort meta $Z$ (Stouffer)"); ax2.set_title("(b) Per-gene meta-analysis\n(green = FDR<0.05)",fontsize=10,fontweight="bold")
plt.tight_layout()
out=f"{FIGDIR}/fig6_gene_signatures.png"; fig.savefig(out,bbox_inches="tight"); plt.close()
print("wrote",out)

# Supp Table S11 (LaTeX): marker meta
L=[r"\begin{table}[h]\centering\small",
   r"\caption{\textbf{Supplementary Table S11.} Association between FM-derived OOF survival risk and marker-gene expression. Spearman correlations (risk vs log$_{1\mathrm{p}}$ TPM) were computed per cohort across all patients and combined by sample-size-weighted Stouffer meta-analysis over eight cohorts; Benjamini--Hochberg FDR across genes. ``Dir.'': cohorts with positive $\rho$.}",
   r"\label{tab:genemeta}",
   r"\begin{tabular}{lccc}\toprule",
   r"\textbf{Gene} & \textbf{Meta $Z$} & \textbf{Meta $p$} & \textbf{Meta FDR} \\ \midrule"]
for _,x in meta.sort_values("meta_p").iterrows():
    bold = r"\textbf" if x.meta_fdr<0.05 else ""
    L.append(f"{bold}{{{x.gene}}} & {x.meta_Z:+.2f} & {x.meta_p:.1e} & {x.meta_fdr:.1e}\\\\")
L+=[r"\bottomrule\end{tabular}\end{table}"]
open(f"{HERE}/supp_table_S11.tex","w").write("\n".join(L)+"\n")
print("wrote supp_table_S11.tex")
print("\nsignature meta:",{s:(round(z,2),round(p,4)) for s,(z,p) in sig_meta.items()})

#!/usr/bin/env python3
"""Generate Supplementary Tables S5 (survival CI), S6 (drug CI), S7 (significance)
   as a LaTeX file (supp_stats_tables.tex) and save the sign-test CSV."""
import os, pandas as pd, numpy as np
from scipy import stats
HERE=os.path.dirname(os.path.abspath(__file__)); DATA=os.path.dirname(HERE); OUT=os.path.join(HERE,"stats_outputs")
NAME={"conch_v15":"CONCH v1.5","virchow2":"Virchow2","ctranspath":"CTransPath",
      "midnight12k":"Midnight-12k","phikon_v2":"Phikon v2","uni_v2":"UNI v2","resnet50":"ResNet-50"}
def tum(t): return t.replace("TCGA-","")

# ---- sign test (mean-of-folds) ----
b=pd.read_csv(os.path.join(DATA,"survival_fullbatch_results/pan_cancer_topk_best_by_tumor_model.csv"))
sv_piv=b.pivot_table(index="Tumor",columns="Model",values="C_index_mean")
dr=pd.read_csv(os.path.join(DATA,"drug_results/ranked_topk_per_tumor_model.tsv"),sep="\t")
dr=dr[dr["rank"]==1]; dr_piv=dr.pivot_table(index="Tumor",columns="Model",values="AUROC_mean")
def signrow(piv,m):
    if m not in piv.columns or "resnet50" not in piv.columns: return (None,None,None)
    ok=piv[[m,"resnet50"]].dropna(); w=int((ok[m]>ok["resnet50"]).sum()); n=len(ok)
    p=stats.binomtest(w,n,0.5,alternative="greater").pvalue; return (w,n,p)
sign=[]
for m in ["conch_v15","virchow2","ctranspath","midnight12k","phikon_v2","uni_v2"]:
    sw,sn,sp=signrow(sv_piv,m); dw,dn,dp=signrow(dr_piv,m)
    sign.append(dict(Model=m,surv_wins=sw,surv_n=sn,surv_p=sp,drug_wins=dw,drug_n=dn,drug_p=dp))
sign=pd.DataFrame(sign); sign.to_csv(os.path.join(OUT,"signtest_vs_baseline.csv"),index=False)

# ---- load CI tables ----
sci=pd.read_csv(os.path.join(OUT,"survival_cindex_CI.csv"))
dci=pd.read_csv(os.path.join(OUT,"drug_auroc_CI.csv"))
sbt=pd.read_csv(os.path.join(OUT,"survival_bootstrap_tests.csv"))
dbt=pd.read_csv(os.path.join(OUT,"drug_bootstrap_tests.csv"))

L=[]
# ===== S5 survival CI =====
L.append(r"% ---- Supp Table S5: survival C-index with 95% CI ----")
L.append(r"\begin{longtable}{llrrrc}")
L.append(r"\caption{\textbf{Supplementary Table S5.} Cross-validated concordance index (C-index) with 95\% confidence interval (CI) for every tumour--model combination at the best top-$K$. The point estimate is the five-fold mean (identical to Table~2); the 95\% CI is derived from the five fold estimates using the $t$-distribution.}\\")
L.append(r"\label{tab:S5}\\")
L.append(r"\toprule \textbf{Tumour} & \textbf{Model} & \textbf{Top-}$K$ & \textbf{N} & \textbf{Events} & \textbf{C-index [95\% CI]}\\ \midrule \endfirsthead")
L.append(r"\toprule \textbf{Tumour} & \textbf{Model} & \textbf{Top-}$K$ & \textbf{N} & \textbf{Events} & \textbf{C-index [95\% CI]}\\ \midrule \endhead")
L.append(r"\bottomrule \endfoot")
for _,r in sci.sort_values(["Tumor","Model"]).iterrows():
    L.append(f"{tum(r.Tumor)} & {NAME.get(r.Model,r.Model)} & {int(r.TOPK)} & {int(r.N)} & {int(r.Events)} & {r.Cindex:.3f} [{r.CI95_low:.3f}, {r.CI95_high:.3f}]\\\\")
L.append(r"\end{longtable}"); L.append("")

# ===== S6 drug CI =====
L.append(r"% ---- Supp Table S6: drug AUROC with 95% CI ----")
L.append(r"\begin{longtable}{llrrrc}")
L.append(r"\caption{\textbf{Supplementary Table S6.} Best-top-$K$ AUROC with 95\% confidence interval (CI) for every evaluable tumour--model combination. The point estimate is the five-fold mean (identical to Table~4); the 95\% CI is derived from the five fold estimates using the $t$-distribution (clipped to $[0,1]$).}\\")
L.append(r"\label{tab:S6}\\")
L.append(r"\toprule \textbf{Tumour} & \textbf{Model} & \textbf{Top-}$K$ & \textbf{N} & \textbf{N$_{+}$} & \textbf{AUROC [95\% CI]}\\ \midrule \endfirsthead")
L.append(r"\toprule \textbf{Tumour} & \textbf{Model} & \textbf{Top-}$K$ & \textbf{N} & \textbf{N$_{+}$} & \textbf{AUROC [95\% CI]}\\ \midrule \endhead")
L.append(r"\bottomrule \endfoot")
for _,r in dci.sort_values(["Tumor","Model"]).iterrows():
    L.append(f"{tum(r.Tumor)} & {NAME.get(r.Model,r.Model)} & {int(r.TOPK)} & {int(r.N)} & {int(r.Npos)} & {r.AUROC:.3f} [{r.CI95_low:.3f}, {r.CI95_high:.3f}]\\\\")
L.append(r"\end{longtable}"); L.append("")

# ===== S7 significance =====
L.append(r"% ---- Supp Table S7: significance vs ResNet-50 baseline ----")
L.append(r"\begin{table}[h]\centering\small")
L.append(r"\caption{\textbf{Supplementary Table S7.} Significance of foundation-model superiority over the ResNet-50 baseline. ``Cohorts $>$ baseline'': number of cohorts (of nine for survival, six for drug resistance) in which the encoder's mean metric exceeded the baseline, with one-sided binomial sign-test $p$. Patient-level paired bootstrap ($2{,}000$ resamples) of the per-cohort metric difference yielded no comparison significant at FDR~$<0.05$ after Benjamini--Hochberg correction for either task; the strongest signals were PAAD/Midnight-12k (survival, $\Delta C=+0.103$, one-sided $p=0.002$) and are listed in the source data.}")
L.append(r"\label{tab:S7}")
L.append(r"\begin{tabular}{lcccc}\toprule")
L.append(r"& \multicolumn{2}{c}{\textbf{Survival (C-index)}} & \multicolumn{2}{c}{\textbf{Drug (AUROC)}}\\ \cmidrule(lr){2-3}\cmidrule(lr){4-5}")
L.append(r"\textbf{Model} & \textbf{Cohorts $>$ base} & \textbf{sign $p$} & \textbf{Cohorts $>$ base} & \textbf{sign $p$}\\ \midrule")
for _,r in sign.iterrows():
    sp=f"{r.surv_p:.3f}" if pd.notna(r.surv_p) else "--"
    dp=f"{r.drug_p:.3f}" if pd.notna(r.drug_p) else "--"
    sw=f"{int(r.surv_wins)}/{int(r.surv_n)}" if pd.notna(r.surv_wins) else "--"
    dw=f"{int(r.drug_wins)}/{int(r.drug_n)}" if pd.notna(r.drug_wins) else "--"
    L.append(f"{NAME.get(r.Model,r.Model)} & {sw} & {sp} & {dw} & {dp}\\\\")
L.append(r"\bottomrule\end{tabular}\end{table}")

open(os.path.join(HERE,"supp_stats_tables.tex"),"w").write("\n".join(L)+"\n")
print("wrote supp_stats_tables.tex")
print("\nSign test summary:")
print(sign.to_string(index=False))

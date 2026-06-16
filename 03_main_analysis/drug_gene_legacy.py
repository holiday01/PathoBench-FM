#!/usr/bin/env python
# coding: utf-8

# In[12]:


#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os, re
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scipy.stats import ttest_ind

# =========================
# CONFIG
# =========================
OOF_DIR = "./drug_results/oof_best"
EXP_PATH = "/home/holiday01/drug_tcga/TCGA_Foundation_Data/TCGA_RNAseq_TPM.csv"
OUTDIR = "./drug_results/gene_expression_by_oof_group"
os.makedirs(OUTDIR, exist_ok=True)

# 分組方式：
#  - "quantile": top/bottom Q (推薦，訊號最乾淨)
#  - "threshold": 0.5 切分
GROUP_MODE = "quantile"
Q = 0.25
THRESH = 0.5

# 只取 Primary Tumor
ONLY_PRIMARY_TUMOR = True

# 你想看的基因（可自行改）
GENES_TO_PLOT = [
    # proliferation
    "MKI67", "TOP2A", "MCM2",
    # immune / cytotoxic
    "CD8A", "GZMB", "PRF1", "IFNG",
    # checkpoint
    "PDCD1", "CD274", "CTLA4",
    # EMT / stroma-ish
    "VIM", "COL1A1"
]

# 每張圖的顯示方式：boxplot + jitter（不靠 seaborn）
JITTER = 0.08


# =========================
# HELPERS
# =========================
def bh_fdr(pvals: np.ndarray) -> np.ndarray:
    p = np.asarray(pvals, dtype=float)
    n = p.size
    order = np.argsort(p)
    ranked = p[order]
    q = ranked * n / (np.arange(1, n + 1))
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty_like(q)
    out[order] = np.clip(q, 0, 1)
    return out

def to_case_id(x: str) -> str:
    x = str(x)
    m = re.match(r"^(TCGA-[A-Z0-9]{2}-[A-Z0-9]{4})", x)
    return m.group(1) if m else np.nan

def load_expression_case_mean():
    exp = pd.read_csv(EXP_PATH)
    if "barcode" not in exp.columns:
        raise ValueError("Expression CSV must contain 'barcode'")

    if ONLY_PRIMARY_TUMOR and "sample_type" in exp.columns:
        exp = exp[exp["sample_type"].astype(str).str.lower().str.contains("primary tumor")].copy()

    exp["case_id"] = exp["barcode"].map(to_case_id)
    exp = exp.dropna(subset=["case_id"]).copy()

    # ---- identify numeric gene columns safely ----
    meta_cols = {"sample_id", "barcode", "sample_type", "case_id"}
    cand_cols = [c for c in exp.columns if c not in meta_cols]

    # convert candidates to numeric (coerce non-numeric to NaN)
    exp_num = exp[cand_cols].apply(pd.to_numeric, errors="coerce")

    # keep columns that are mostly numeric (avoid UUID-like columns)
    # 99% non-null after coercion is a safe threshold for gene TPM columns
    nonnull_ratio = exp_num.notna().mean(axis=0)
    gene_cols = nonnull_ratio[nonnull_ratio >= 0.99].index.tolist()

    # rebuild dataframe with numeric genes only
    exp2 = pd.concat([exp[["case_id"]].reset_index(drop=True),
                      exp_num[gene_cols].reset_index(drop=True)], axis=1)

    # case mean
    exp_case = exp2.groupby("case_id", as_index=False)[gene_cols].mean()

    print(f"[Expr] candidates={len(cand_cols):,} kept_numeric_genes={len(gene_cols):,}")
    bad_cols = [c for c in cand_cols if c not in gene_cols][:10]
    if bad_cols:
        print(f"[Expr] dropped_non_numeric_example: {bad_cols}")

    return exp_case

def plot_gene_box_jitter(df, gene, out_png, title_prefix=""):
    """
    df: has columns pred_group + gene values (TPM)
    plot log1p(TPM)
    """
    groups = ["LowRisk", "HighRisk"] if "LowRisk" in df["pred_group"].unique() else ["PredNonResistant", "PredResistant"]
    vals = []
    for g in groups:
        v = np.log1p(df.loc[df["pred_group"] == g, gene].astype(float).values)
        vals.append(v)

    # t-test
    p = np.nan
    if len(vals[0]) >= 3 and len(vals[1]) >= 3:
        p = ttest_ind(vals[1], vals[0], equal_var=False, nan_policy="omit").pvalue

    fig = plt.figure(figsize=(5.2, 4.6))
    ax = plt.gca()

    ax.boxplot(vals, tick_labels=groups, showfliers=False)

    # jitter points
    for i, v in enumerate(vals, start=1):
        x = np.random.normal(loc=i, scale=JITTER, size=len(v))
        ax.scatter(x, v, s=10, alpha=0.6)

    ax.set_ylabel("log1p(TPM)")
    if np.isfinite(p):
        ax.set_title(f"{title_prefix} {gene} | t-test p={p:.2e}")
    else:
        ax.set_title(f"{title_prefix} {gene}")

    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_png, dpi=220)
    plt.close(fig)
    return p

def safe_mkdir(p):
    os.makedirs(p, exist_ok=True)


# =========================
# MAIN
# =========================
def main():
    print("Loading expression (case-mean)...")
    exp_case = load_expression_case_mean()
    exp_case = exp_case.set_index("case_id")

    oof_files = list_oof_files()
    print(f"Found OOF files: {len(oof_files)}")

    # 檢查哪些基因真的存在
    genes_available = [g for g in GENES_TO_PLOT if g in exp_case.columns]
    genes_missing = [g for g in GENES_TO_PLOT if g not in exp_case.columns]
    print("Genes available:", genes_available)
    if genes_missing:
        print("⚠️ Genes missing in expression file:", genes_missing)

    for fp in oof_files:
        oof = pd.read_csv(fp, sep="\t")
        if "case_id" not in oof.columns or "oof_prob" not in oof.columns:
            print(f"[Skip] {os.path.basename(fp)} missing case_id/oof_prob")
            continue

        # Tumor/Model info
        tumor = oof["Tumor"].iloc[0] if "Tumor" in oof.columns else "NA"
        model = oof["Model"].iloc[0] if "Model" in oof.columns else "NA"
        topk  = int(oof["TOPK"].iloc[0]) if "TOPK" in oof.columns else -1

        oof2 = assign_groups(oof)
        if oof2.empty:
            print(f"[Skip] grouping empty: {os.path.basename(fp)}")
            continue

        # merge
        keep_ids = oof2["case_id"].astype(str).values
        exp_sub = exp_case.loc[exp_case.index.intersection(keep_ids)].copy()
        if exp_sub.empty:
            print(f"[Skip] no overlap with expression: {os.path.basename(fp)}")
            continue

        merged = oof2.set_index("case_id").join(exp_sub, how="inner").reset_index()

        # group sizes
        gcounts = merged["pred_group"].value_counts().to_dict()
        print(f"✅ {tumor} | {model} | TOPK={topk} | merged={len(merged)} | groups={gcounts}")

        # output folder per tumor/model
        out_subdir = os.path.join(OUTDIR, tumor, model, f"TOPK{topk}_{GROUP_MODE}")
        safe_mkdir(out_subdir)

        # per-gene plots + pvals
        pvals = []
        genes_done = []
        for g in genes_available:
            out_png = os.path.join(out_subdir, f"{g}.png")
            p = plot_gene_box_jitter(
                merged, g, out_png,
                title_prefix=f"{model} |"
            )
            genes_done.append(g)
            pvals.append(p if np.isfinite(p) else 1.0)

        # save stats table
        if genes_done:
            fdr = bh_fdr(np.array(pvals, dtype=float))
            stat = pd.DataFrame({
                "gene": genes_done,
                "t_test_p": pvals,
                "fdr": fdr,
                "group_mode": GROUP_MODE,
                "tumor": tumor,
                "model": model,
                "topk": topk,
                "n_total": len(merged),
                "n_group1": int((merged["pred_group"].isin(["HighRisk","PredResistant"])).sum()),
                "n_group0": int((merged["pred_group"].isin(["LowRisk","PredNonResistant"])).sum()),
            }).sort_values(["fdr","t_test_p"])
            stat.to_csv(os.path.join(out_subdir, "gene_stats.tsv"), sep="\t", index=False)

    print("✅ DONE. Output:", OUTDIR)

if __name__ == "__main__":
    main()


# In[ ]:





#!/usr/bin/env python
# coding: utf-8

# In[1]:


#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import re
import numpy as np
import pandas as pd

# ============================================================
# CONFIG
# ============================================================
sample_sheet = "/home/holiday01/foundation/trident/gdc_sample_sheet_merged.tsv"
drug_response_csv = "/home/holiday01/drug_tcga/tcga_paire.csv"

TUMORS = [
    "TCGA-BRCA","TCGA-COAD","TCGA-STAD","TCGA-LGG","TCGA-HNSC",
    "TCGA-SKCM","TCGA-CESC","TCGA-LUAD","TCGA-PAAD"
]

# ✅ 你指定輸出資料夾
OUTDIR = "./survival_fullbatch_results"
os.makedirs(OUTDIR, exist_ok=True)

OUT_PATIENT_LABELS = os.path.join(OUTDIR, "patient_resistance_labels.tsv")
OUT_TUMOR_SUMMARY   = os.path.join(OUTDIR, "tumor_resistance_summary.tsv")
OUT_TUMOR_RESPDIST  = os.path.join(OUTDIR, "tumor_response_distribution.tsv")

# 你原本的門檻（可自行調整）
MIN_LABELED = 50
MIN_POS = 10
MIN_NEG = 10


# ============================================================
# HELPERS
# ============================================================
def ensure_cols(samples_df: pd.DataFrame):
    samples_df = samples_df.copy()
    samples_df["pid"] = samples_df["File Name"].astype(str).apply(lambda x: re.sub(r"\.svs$", "", x))
    samples_df["case_id"] = samples_df["pid"].astype(str).apply(lambda x: "-".join(x.split("-")[:3]))
    return samples_df

def aggregate_resistance_by_patient(drug_df: pd.DataFrame) -> pd.DataFrame:
    """
    Patient-level label:
      resistant (1) if ANY response indicates progression (e.g. 'clinical progressive disease')
      non-resistant (0) if ANY response in {CR/PR/SD} AND no progression evidence
      else NA
    returns: columns [barcode, resistant]
    """
    required = ["bcr_patient_barcode", "measure_of_response"]
    missing = [c for c in required if c not in drug_df.columns]
    if missing:
        raise ValueError(f"drug_response_df missing columns: {missing}")

    df = drug_df.copy()
    df["barcode"] = df["bcr_patient_barcode"].astype(str).str.strip()
    # ✅ 保險：統一成病人層級 TCGA-XX-YYYY
    df["barcode"] = df["barcode"].map(lambda x: "-".join(str(x).split("-")[:3]))

    resp = df["measure_of_response"].astype(str).str.strip().str.lower()

    # 你的資料明確有：clinical progressive disease
    # 所以用 contains('progress') 就能抓到
    df["is_resistant"] = resp.str.contains("progress", na=False).astype(int)

    # non-resistant：CR/PR/SD
    nonres_set = {"complete response", "partial response", "stable disease"}
    df["is_nonres"] = resp.isin(nonres_set).astype(int)

    # 病人層級：any progression => resistant=1
    g = df.groupby("barcode").agg(
        any_resistant=("is_resistant", "max"),
        any_nonres=("is_nonres", "max"),
    ).reset_index()

    # label rule:
    # 1) any_resistant -> 1
    # 2) else if any_nonres -> 0
    # 3) else NA
    y = np.where(g["any_resistant"].values == 1, 1,
                 np.where(g["any_nonres"].values == 1, 0, np.nan))

    out = pd.DataFrame({"barcode": g["barcode"].values, "resistant": y})

    # debug summary
    n = len(out)
    n1 = int(np.nansum(out["resistant"].values == 1))
    n0 = int(np.nansum(out["resistant"].values == 0))
    nna = int(np.sum(pd.isna(out["resistant"])))

    print("\n[Drug→Resistance aggregation]")
    print(f"  patients total: {n}")
    print(f"  resistant=1   : {n1}")
    print(f"  non-res=0     : {n0}")
    print(f"  NA            : {nna}")
    if (n1 + n0) > 0:
        print(f"  resistant rate: {n1/(n1+n0):.1%}")

    return out

def ratio_counts(s: pd.Series):
    s = s.dropna()
    if len(s) == 0:
        return "NA", "NA"
    vc = s.value_counts()
    rt = (vc / vc.sum() * 100).round(1)
    counts = "; ".join([f"{k}:{v}" for k, v in vc.items()])
    ratios = "; ".join([f"{k}:{v}%" for k, v in rt.items()])
    return counts, ratios


# ============================================================
# MAIN
# ============================================================
def main():
    # ---- load sample sheet (to know tumor membership) ----
    print("Loading sample sheet...")
    samples = pd.read_table(sample_sheet)[["File ID", "File Name", "Project ID"]].copy()
    samples = ensure_cols(samples)

    # ---- load drug response ----
    print("Loading drug response...")
    drug_df = pd.read_csv(drug_response_csv)

    # ---- patient-level resistant labels ----
    patient_labels = aggregate_resistance_by_patient(drug_df)
    patient_labels = patient_labels.dropna(subset=["barcode"]).copy()

    # save patient labels
    patient_labels.to_csv(OUT_PATIENT_LABELS, sep="\t", index=False)
    print(f"✅ Saved patient labels: {OUT_PATIENT_LABELS}")

    # map
    resp_map = dict(zip(patient_labels["barcode"], patient_labels["resistant"]))

    # ---- response distribution per tumor (raw response strings) ----
    # 這個表幫你確認每癌別 CR/PR/SD/PD 分佈
    rows_resp = []
    drug_df2 = drug_df.copy()
    drug_df2["barcode"] = drug_df2["bcr_patient_barcode"].astype(str).str.strip().map(lambda x: "-".join(str(x).split("-")[:3]))
    drug_df2["resp_norm"] = drug_df2["measure_of_response"].astype(str).str.strip().str.lower()

    # ---- tumor-level summary (labeled counts) ----
    rows_sum = []

    for tumor in TUMORS:
        tumor_samples = samples[samples["Project ID"] == tumor].copy()
        tumor_cases = tumor_samples["case_id"].drop_duplicates()

        # resistance labels for these patients
        y = pd.Series([resp_map.get(cid, np.nan) for cid in tumor_cases], name="resistant")
        labeled = y.dropna()

        n_labeled = int(labeled.shape[0])
        n_pos = int((labeled == 1).sum())
        n_neg = int((labeled == 0).sum())

        print("\n" + "="*95)
        print(f"Tumor: {tumor} | labeled patients={n_labeled} | resistant(1)={n_pos} | non-res(0)={n_neg}")
        print("="*95)

        # response distribution (raw, from drug_df) for this tumor's patients
        sub_drug = drug_df2[drug_df2["barcode"].isin(set(tumor_cases))]
        resp_counts, resp_ratios = ratio_counts(sub_drug["resp_norm"])

        rows_resp.append({
            "Tumor": tumor,
            "Patients_in_WSI_sheet": int(len(tumor_cases)),
            "Drug_records_matched": int(len(sub_drug)),
            "measure_of_response_counts": resp_counts,
            "measure_of_response_ratios": resp_ratios,
        })

        # imbalance check
        ok = (n_labeled >= MIN_LABELED and n_pos >= MIN_POS and n_neg >= MIN_NEG)

        rows_sum.append({
            "Tumor": tumor,
            "Patients_in_WSI_sheet": int(len(tumor_cases)),
            "Patients_labeled": n_labeled,
            "Resistant_1": n_pos,
            "NonResistant_0": n_neg,
            "Resistant_rate": (n_pos / n_labeled) if n_labeled > 0 else np.nan,
            "Pass_threshold": bool(ok),
        })

        if not ok:
            print(f"❌ Skip {tumor}: too few labeled / class imbalance (need >= {MIN_LABELED}, pos/neg >= {MIN_POS})")
        else:
            print("✅ Pass thresholds (can train classifier)")

    df_sum = pd.DataFrame(rows_sum).sort_values("Tumor")
    df_resp = pd.DataFrame(rows_resp).sort_values("Tumor")

    df_sum.to_csv(OUT_TUMOR_SUMMARY, sep="\t", index=False)
    df_resp.to_csv(OUT_TUMOR_RESPDIST, sep="\t", index=False)

    print("\n✅ Saved tumor summary:", OUT_TUMOR_SUMMARY)
    print("✅ Saved tumor response distribution:", OUT_TUMOR_RESPDIST)

    print("\n" + "="*95)
    print("Tumor resistance summary")
    print("="*95)
    print(df_sum.to_string(index=False))

    print("\n" + "="*95)
    print("Tumor drug response distribution (raw strings)")
    print("="*95)
    print(df_resp.to_string(index=False))


if __name__ == "__main__":
    main()


# In[2]:


#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os, re, math
import numpy as np
import pandas as pd
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.optim as optim

from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, average_precision_score, balanced_accuracy_score, accuracy_score

import matplotlib.pyplot as plt


# ============================================================
# CONFIG
# ============================================================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
RANDOM_STATE = 42
N_FOLDS = 5

# ---- training (full-batch) ----
LR = 2e-4
WEIGHT_DECAY = 1e-4
EPOCHS = 200
PATIENCE = 25
CLIP_GRAD = 1.0
DROPOUT = 0.2

# ---- TOPK grid ----
TOPK_LIST = [10, 20, 30, 40, 50, 100]

# ---- label thresholds ----
MIN_LABELED_PATIENTS = 50
MIN_POS = 10
MIN_NEG = 10

# ---- data ----
sample_sheet = "/home/holiday01/foundation/trident/gdc_sample_sheet_merged.tsv"
drug_response_csv = "/home/holiday01/drug_tcga/tcga_paire.csv"

TUMORS = [
    "TCGA-BRCA","TCGA-COAD","TCGA-STAD","TCGA-LGG","TCGA-HNSC",
    "TCGA-SKCM","TCGA-CESC","TCGA-LUAD","TCGA-PAAD"
]

# ---- tile npy root ----
CACHED_TILES_ROOT = "/mnt/10t/cached_tiles_npy"

# ---- model dirs (lowercase only) ----
MODEL_DIRS = {
    "conch_v15": "conch_v15",
    "virchow2": "virchow2",
    "ctranspath": "ctranspath",
    "midnight12k": "midnight12k",
    "phikon_v2": "phikon_v2",
    "resnet50": "resnet50",
    "uni_v2": "uni_v2",
}

# ---- output ----
OUTDIR = "./drug_results"
FIGDIR = os.path.join(OUTDIR, "figs_resistance")
os.makedirs(OUTDIR, exist_ok=True)
os.makedirs(FIGDIR, exist_ok=True)

OUT_GRID = os.path.join(OUTDIR, "resistance_topk_grid_cv_metrics.csv")
OUT_BEST = os.path.join(OUTDIR, "resistance_best_by_tumor_model.csv")
OUT_EXCL = os.path.join(OUTDIR, "excluded_log.tsv")
OUT_LABELS = os.path.join(OUTDIR, "patient_resistance_labels.tsv")

print("Using device:", DEVICE)


# ============================================================
# LABEL: drug response → patient resistance (PD=1 else 0)
# ============================================================
POSITIVE_RESPONSES = {"complete response", "partial response", "stable disease"}
PROGRESSIVE = {"clinical progressive disease"}

def aggregate_resistance_by_patient(df: pd.DataFrame) -> pd.DataFrame:
    required = ["bcr_patient_barcode", "measure_of_response"]
    miss = [c for c in required if c not in df.columns]
    if miss:
        raise ValueError(f"drug_response_csv missing columns: {miss}")

    resp = df["measure_of_response"].astype(str).str.strip().str.lower()

    df0 = df.copy()
    df0["_is_pd"] = resp.isin({x.lower() for x in PROGRESSIVE}).astype(int)
    df0["_is_pos"] = resp.isin({x.lower() for x in POSITIVE_RESPONSES}).astype(int)

    # resistant=1 if ANY PD
    # non-resistant=0 if NO PD AND has at least one positive response (CR/PR/SD)
    g = df0.groupby("bcr_patient_barcode").agg(
        any_pd=("_is_pd", "max"),
        any_pos=("_is_pos", "max"),
        n_records=("measure_of_response", "size")
    ).reset_index()

    def label_row(r):
        if r["any_pd"] == 1:
            return 1
        # if never PD, require at least one positive response to call non-resistant
        if r["any_pd"] == 0 and r["any_pos"] == 1:
            return 0
        # otherwise ambiguous -> NA (e.g., no PD but also no CR/PR/SD)
        return np.nan

    g["resistant_label"] = g.apply(label_row, axis=1)
    g = g.rename(columns={"bcr_patient_barcode": "barcode"})
    return g[["barcode", "resistant_label", "n_records"]]


# ============================================================
# SAMPLE SHEET helpers
# ============================================================
def ensure_cols(samples_df: pd.DataFrame):
    df = samples_df.copy()
    df["pid"] = df["File Name"].astype(str).apply(lambda x: re.sub(r"\.svs$", "", x))
    df["case_id"] = df["pid"].astype(str).apply(lambda x: "-".join(x.split("-")[:3]))
    return df


# ============================================================
# IO: load tile npy
# ============================================================
def load_tile_npy(model_name: str, slide_id: str):
    folder = MODEL_DIRS[model_name]
    p = os.path.join(CACHED_TILES_ROOT, folder, f"{slide_id}.npy")
    if not os.path.exists(p):
        return None
    try:
        x = np.load(p)
        if x.ndim != 2:
            return None
        if x.shape[0] < 1 or x.shape[1] < 8:
            return None
        if np.any(~np.isfinite(x)):
            return None
        return x
    except Exception:
        return None


# ============================================================
# TILE -> SLIDE pooling  (可調 percentile)
# ============================================================
def slide_pool(tile_feats: np.ndarray, percentile=90):
    mu = tile_feats.mean(axis=0)
    pp = np.percentile(tile_feats, percentile, axis=0)
    mx = tile_feats.max(axis=0)
    return np.concatenate([mu, pp, mx], axis=0)


# ============================================================
# BUILD patient slide bags
# bag: (n_slides, F), label: y
# ============================================================
def build_patient_slide_bags_for_resistance(samples_df: pd.DataFrame, resp_map: dict, model_name: str, percentile=90):
    bags, ys, case_ids = [], [], []
    missing_pat_label = 0
    missing_slide_npy = 0

    for case_id, g in samples_df.groupby("case_id"):
        y = resp_map.get(case_id, np.nan)
        if pd.isna(y):
            missing_pat_label += 1
            continue

        slide_vecs = []
        for pid in g["pid"].tolist():
            tile = load_tile_npy(model_name, pid)
            if tile is None:
                missing_slide_npy += 1
                continue
            slide_vecs.append(slide_pool(tile, percentile=percentile))

        if len(slide_vecs) == 0:
            continue

        bags.append(np.stack(slide_vecs, axis=0))
        ys.append(int(y))
        case_ids.append(case_id)

    return bags, np.array(ys, dtype=int), case_ids, missing_pat_label, missing_slide_npy


def pad_slide_bags(bags_list):
    N = len(bags_list)
    F = bags_list[0].shape[1]
    Smax = max(b.shape[0] for b in bags_list)

    X = np.zeros((N, Smax, F), dtype=np.float32)
    M = np.zeros((N, Smax), dtype=np.float32)

    for i, b in enumerate(bags_list):
        s = b.shape[0]
        X[i, :s] = b.astype(np.float32)
        M[i, :s] = 1.0

    return X, M


# ============================================================
# Model: slide MLP -> slide logit -> TOPK mean -> patient logit
# ============================================================
class SlideTopKClassifier(nn.Module):
    def __init__(self, in_dim, hidden=(256,128,64), dropout=0.2, topk=5):
        super().__init__()
        self.topk = topk
        layers = []
        d = in_dim
        for h in hidden:
            layers += [nn.Linear(d, h), nn.ReLU(), nn.Dropout(dropout)]
            d = h
        self.backbone = nn.Sequential(*layers)
        self.slide_head = nn.Linear(d, 1)

        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, X_pad, mask):
        N, S, F = X_pad.shape
        x = X_pad.reshape(N*S, F)
        h = self.backbone(x)
        slide_logit = self.slide_head(h).reshape(N, S)  # (N,S)

        slide_logit = slide_logit.masked_fill(mask == 0, float("-inf"))

        k = min(self.topk, S)
        topk_vals, _ = torch.topk(slide_logit, k=k, dim=1)  # (N,k)

        topk_vals = torch.where(torch.isfinite(topk_vals), topk_vals, torch.zeros_like(topk_vals))

        valid_counts = mask.sum(dim=1)
        k_eff = torch.clamp(valid_counts, min=1.0, max=float(self.topk))

        patient_logit = topk_vals.sum(dim=1) / k_eff
        return patient_logit  # (N,)


# ============================================================
# TRAIN (full-batch) + metrics
# ============================================================
@torch.no_grad()
def eval_metrics(model, X_t, M_t, y_true_np):
    model.eval()
    logits = model(X_t, M_t).detach().cpu().numpy()
    prob = 1.0 / (1.0 + np.exp(-logits))

    # handle rare edge cases (all 0 or all 1)
    auroc = np.nan
    auprc = np.nan
    if len(np.unique(y_true_np)) >= 2:
        auroc = roc_auc_score(y_true_np, prob)
        auprc = average_precision_score(y_true_np, prob)

    pred = (prob >= 0.5).astype(int)
    acc = accuracy_score(y_true_np, pred)
    bacc = balanced_accuracy_score(y_true_np, pred)

    return {
        "AUROC": float(auroc) if not np.isnan(auroc) else np.nan,
        "AUPRC": float(auprc) if not np.isnan(auprc) else np.nan,
        "ACC": float(acc),
        "BACC": float(bacc),
    }


def train_fullbatch_one_fold(Xtr, Mtr, ytr, Xva, Mva, yva, topk=5):
    Xtr_t = torch.tensor(Xtr, dtype=torch.float32, device=DEVICE)
    Mtr_t = torch.tensor(Mtr, dtype=torch.float32, device=DEVICE)
    ytr_t = torch.tensor(ytr, dtype=torch.float32, device=DEVICE)

    Xva_t = torch.tensor(Xva, dtype=torch.float32, device=DEVICE)
    Mva_t = torch.tensor(Mva, dtype=torch.float32, device=DEVICE)

    model = SlideTopKClassifier(in_dim=Xtr.shape[2], dropout=DROPOUT, topk=topk).to(DEVICE)
    opt = optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)

    # imbalance: pos_weight = neg/pos
    pos = max(1, int(np.sum(ytr == 1)))
    neg = max(1, int(np.sum(ytr == 0)))
    pos_weight = torch.tensor([neg / pos], dtype=torch.float32, device=DEVICE)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    best = -1
    best_state = None
    patience = 0

    for epoch in range(1, EPOCHS + 1):
        model.train()
        opt.zero_grad()

        logits = model(Xtr_t, Mtr_t)
        loss = criterion(logits, ytr_t)

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP_GRAD)
        opt.step()

        met = eval_metrics(model, Xva_t, Mva_t, yva)
        auroc = met["AUROC"]
        score = auroc if not np.isnan(auroc) else met["BACC"]  # fallback if AUROC nan

        if score > best:
            best = score
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            patience = 0
        else:
            patience += 1

        if epoch % 25 == 0:
            print(f"         Epoch {epoch:4d}: AUROC={met['AUROC']:.4f}  AUPRC={met['AUPRC']:.4f}  BACC={met['BACC']:.4f}")

        if patience >= PATIENCE:
            break

    if best_state is not None:
        model.load_state_dict(best_state)

    # final metrics
    met = eval_metrics(model, Xva_t, Mva_t, yva)
    return met


def run_cv_topk_fullbatch(bags, y, topk=5):
    N = len(bags)
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)

    fold_metrics = []

    for fi, (tr_idx, va_idx) in enumerate(skf.split(np.zeros(N), y), start=1):
        # scaler on TRAIN slides only
        Xtr_flat = np.concatenate([bags[i] for i in tr_idx], axis=0)
        scaler = StandardScaler().fit(Xtr_flat)

        bags_tr = [scaler.transform(bags[i]) for i in tr_idx]
        bags_va = [scaler.transform(bags[i]) for i in va_idx]

        Xtr, Mtr = pad_slide_bags(bags_tr)
        Xva, Mva = pad_slide_bags(bags_va)

        ytr = y[tr_idx]
        yva = y[va_idx]

        met = train_fullbatch_one_fold(Xtr, Mtr, ytr, Xva, Mva, yva, topk=topk)
        fold_metrics.append(met)
        print(f"         Fold {fi}/{N_FOLDS}: AUROC={met['AUROC']:.4f}  AUPRC={met['AUPRC']:.4f}  BACC={met['BACC']:.4f}")

    dfm = pd.DataFrame(fold_metrics)
    out = {
        "AUROC_mean": float(dfm["AUROC"].mean(skipna=True)),
        "AUROC_std": float(dfm["AUROC"].std(skipna=True)),
        "AUPRC_mean": float(dfm["AUPRC"].mean(skipna=True)),
        "AUPRC_std": float(dfm["AUPRC"].std(skipna=True)),
        "BACC_mean": float(dfm["BACC"].mean(skipna=True)),
        "BACC_std": float(dfm["BACC"].std(skipna=True)),
        "ACC_mean": float(dfm["ACC"].mean(skipna=True)),
        "ACC_std": float(dfm["ACC"].std(skipna=True)),
        "fold_AUROC": ";".join([f"{x:.4f}" if not np.isnan(x) else "nan" for x in dfm["AUROC"].values]),
        "fold_AUPRC": ";".join([f"{x:.4f}" if not np.isnan(x) else "nan" for x in dfm["AUPRC"].values]),
        "fold_BACC": ";".join([f"{x:.4f}" for x in dfm["BACC"].values]),
    }
    return out


# ============================================================
# PLOTTING: boxplot grid (each subplot = one TOPK)
# x=cancer, box=distribution across models (AUROC)
# ============================================================
def plot_boxplot_grid_by_topk(df_grid, metric="AUROC_mean", out_png=None):
    # df_grid columns: Tumor, Model, TOPK, AUROC_mean...
    ks = sorted(df_grid["TOPK"].unique().tolist())
    tumors = [t for t in TUMORS if t in df_grid["Tumor"].unique()]
    ncol = 2
    nrow = int(math.ceil(len(ks)/ncol))

    fig, axes = plt.subplots(nrow, ncol, figsize=(14, 5*nrow), squeeze=False)
    axes = axes.flatten()

    for idx, k in enumerate(ks):
        ax = axes[idx]
        sub = df_grid[df_grid["TOPK"] == k].copy()
        data = []
        labels = []
        for tumor in tumors:
            vals = sub.loc[sub["Tumor"] == tumor, metric].dropna().values
            data.append(vals)
            labels.append(tumor.replace("TCGA-", ""))

        ax.boxplot(data, labels=labels, showfliers=False)
        ax.set_title(f"{metric} across Models per Cancer (TOPK={k})")
        ax.set_ylabel(metric)
        ax.grid(True, axis="y", alpha=0.3)
        ax.tick_params(axis="x", rotation=45)

    # remove empty axes
    for j in range(len(ks), len(axes)):
        fig.delaxes(axes[j])

    fig.tight_layout()
    if out_png:
        fig.savefig(out_png, dpi=200)
    plt.close(fig)


# ============================================================
# MAIN
# ============================================================
def main():
    excluded = []

    print("Loading sample sheet...")
    samples = pd.read_table(sample_sheet)[["File ID", "File Name", "Project ID"]].copy()
    samples = ensure_cols(samples)

    print("Loading drug response...")
    drug = pd.read_csv(drug_response_csv)
    print("\nColumns:", list(drug.columns))

    # patient-level resistance labels
    patient_labels = aggregate_resistance_by_patient(drug).dropna(subset=["resistant_label"]).copy()
    print("\n[Drug→Resistance aggregation]")
    print("  patients total:", len(patient_labels))
    print("  resistant=1   :", int((patient_labels["resistant_label"]==1).sum()))
    print("  non-res=0     :", int((patient_labels["resistant_label"]==0).sum()))
    print("  NA            :", int(patient_labels["resistant_label"].isna().sum()))
    print("  resistant rate:", float((patient_labels["resistant_label"]==1).mean()))

    patient_labels.to_csv(OUT_LABELS, sep="\t", index=False)
    print("✅ Saved patient labels:", OUT_LABELS)

    # map: case_id -> label (TCGA barcode)
    # 你的 case_id 格式就是 "TCGA-XX-YYYY"
    resp_map = dict(zip(patient_labels["barcode"], patient_labels["resistant_label"].astype(int)))

    results = []

    for tumor in TUMORS:
        tumor_samples = samples[samples["Project ID"] == tumor].copy()
        tumor_cases = tumor_samples["case_id"].drop_duplicates()

        y_series = pd.Series([resp_map.get(cid, np.nan) for cid in tumor_cases], name="y")
        labeled = y_series.dropna().astype(int)

        n_lab = int(labeled.shape[0])
        n_pos = int((labeled == 1).sum())
        n_neg = int((labeled == 0).sum())

        print("\n" + "="*95)
        print(f"Tumor: {tumor} | labeled patients={n_lab} | resistant(1)={n_pos} | non-res(0)={n_neg}")
        print("="*95)

        if (n_lab < MIN_LABELED_PATIENTS) or (n_pos < MIN_POS) or (n_neg < MIN_NEG):
            reason = f"skip tumor: need labeled>= {MIN_LABELED_PATIENTS}, pos/neg >= {MIN_POS}/{MIN_NEG}"
            excluded.append({"Tumor": tumor, "Model": "ALL", "TOPK": "ALL", "Reason": reason,
                             "n_labeled": n_lab, "n_pos": n_pos, "n_neg": n_neg})
            print("❌", reason)
            continue

        # build per model
        for model_name in MODEL_DIRS.keys():
            model_dir = os.path.join(CACHED_TILES_ROOT, MODEL_DIRS[model_name])
            if not os.path.isdir(model_dir):
                reason = f"missing model dir: {model_dir}"
                excluded.append({"Tumor": tumor, "Model": model_name, "TOPK": "ALL", "Reason": reason,
                                 "n_labeled": n_lab, "n_pos": n_pos, "n_neg": n_neg})
                print("  ->", model_name, "❌", reason)
                continue

            print(f"\n  -> Build bags once: {tumor} | {model_name}")
            bags, y, case_ids, miss_label, miss_npy = build_patient_slide_bags_for_resistance(
                samples_df=tumor_samples[["pid", "case_id"]],
                resp_map=resp_map,
                model_name=model_name,
                percentile=90
            )

            if len(bags) < MIN_LABELED_PATIENTS:
                reason = f"too few usable patients after join: {len(bags)} (missing_label={miss_label}, missing_npy={miss_npy})"
                excluded.append({"Tumor": tumor, "Model": model_name, "TOPK": "ALL", "Reason": reason,
                                 "n_labeled": len(bags), "n_pos": int((y==1).sum()), "n_neg": int((y==0).sum())})
                print("     ❌", reason)
                continue

            # check usable class balance after join
            if int((y==1).sum()) < MIN_POS or int((y==0).sum()) < MIN_NEG:
                reason = f"class imbalance after join: pos={int((y==1).sum())}, neg={int((y==0).sum())}"
                excluded.append({"Tumor": tumor, "Model": model_name, "TOPK": "ALL", "Reason": reason,
                                 "n_labeled": len(bags), "n_pos": int((y==1).sum()), "n_neg": int((y==0).sum())})
                print("     ❌", reason)
                continue

            # run TOPK grid
            for topk in TOPK_LIST:
                print(f"     >>> Run TOPK={topk}")
                met = run_cv_topk_fullbatch(bags, y, topk=topk)

                row = {
                    "Task": "DrugResistance",
                    "Tumor": tumor,
                    "Model": model_name,
                    "TOPK": int(topk),
                    "N_patients": int(len(bags)),
                    "N_pos": int((y==1).sum()),
                    "N_neg": int((y==0).sum()),
                }
                row.update(met)
                results.append(row)

                pd.DataFrame(results).to_csv(OUT_GRID, index=False)

    # save excluded log
    if len(excluded) > 0:
        pd.DataFrame(excluded).to_csv(OUT_EXCL, sep="\t", index=False)
        print("\n✅ Saved excluded log:", OUT_EXCL)

    if len(results) == 0:
        print("\n❌ No results.")
        return

    df = pd.DataFrame(results)
    df.to_csv(OUT_GRID, index=False)
    print("\n✅ Saved grid metrics:", OUT_GRID)

    # best per Tumor×Model by AUROC_mean
    best_rows = []
    for (tumor, model), sub in df.groupby(["Tumor", "Model"]):
        sub2 = sub.dropna(subset=["AUROC_mean"]).copy()
        if len(sub2) == 0:
            continue
        r = sub2.loc[sub2["AUROC_mean"].idxmax()]
        best_rows.append(r)
    df_best = pd.DataFrame(best_rows).reset_index(drop=True)
    df_best.to_csv(OUT_BEST, index=False)
    print("✅ Saved best table:", OUT_BEST)

    # plots
    outP = os.path.join(FIGDIR, "boxplot_grid_by_topk_AUROC.png")
    plot_boxplot_grid_by_topk(df, metric="AUROC_mean", out_png=outP)
    print("✅ Saved figure:", outP)

    # quick summary
    print("\n" + "="*95)
    print("SUMMARY: AUROC_mean (best TOPK) per Tumor×Model")
    print("="*95)
    piv = df_best.pivot_table(index="Tumor", columns="Model", values="AUROC_mean", aggfunc="mean")
    print(piv.round(4).to_string())


if __name__ == "__main__":
    main()


# In[2]:


#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Drug Resistance Profiling (TCGA) — Full Pipeline
================================================
What this script does (end-to-end):

1) Build patient-level resistance labels from drug_response_csv
   - resistant=1 if ANY record is PD ("clinical progressive disease")
   - non-resistant=0 if NO PD and has at least one {CR/PR/SD}
   - otherwise ambiguous -> excluded

2) For each Tumor × Model × TOPK:
   - Build patient slide-bags from cached tile npy features
   - 5-fold Stratified CV training (full-batch)
   - Save AUROC/AUPRC/ACC/BACC fold metrics (mean/std)

3) For each Tumor × Model:
   - Pick BEST TOPK by AUROC_mean
   - Re-run CV to export OOF predictions (oof_prob) per patient
   - Also export n_slides per patient (bag size)

4) Auto-summary tables:
   - grid metrics table (Tumor×Model×TOPK)
   - best-by table (Tumor×Model best TOPK)
   - topk-ranked table (Tumor×Model sorted by AUROC_mean)
   - model-level summary across tumors (mean AUROC/AUPRC, stability std)
   - tumor-level summary across models (mean AUROC/AUPRC)
   - excluded log

5) Auto-figures (optional but included):
   - (A) AUROC/AUPRC bar per tumor for best TOPK
   - (B) correlation heatmap (OOF prob vs label) Tumor×Model
   - (C) subgroup example: LUAD n_slides High/Low (AUROC bars)
   - (D) TOPK sensitivity curve in LUAD for top-2 models
   - (E) best TOPK heatmap Tumor×Model
   - (S) boxplot grid by TOPK (AUROC_mean across models per tumor) — Supplementary-style

Run:
  python drug_resistance_full_pipeline.py

Notes:
- This pipeline is "drug resistance" not per-drug prediction (because labels are aggregated across records).
- If you later want per-drug / per-class drug categories, your labels must be drug-specific.
"""

import os
import re
import math
import numpy as np
import pandas as pd
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.optim as optim

from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    balanced_accuracy_score,
    accuracy_score,
)
from scipy.stats import pearsonr

import matplotlib.pyplot as plt


# ============================================================
# CONFIG
# ============================================================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
RANDOM_STATE = 42
N_FOLDS = 5

# ---- training (full-batch) ----
LR = 2e-4
WEIGHT_DECAY = 1e-4
EPOCHS = 200
PATIENCE = 25
CLIP_GRAD = 1.0
DROPOUT = 0.2

# ---- TOPK grid ----
TOPK_LIST = [10, 20, 30, 40, 50, 100]

# ---- label thresholds ----
MIN_LABELED_PATIENTS = 50
MIN_POS = 10
MIN_NEG = 10

# ---- data ----
sample_sheet = "/home/holiday01/foundation/trident/gdc_sample_sheet_merged.tsv"
drug_response_csv = "/home/holiday01/drug_tcga/tcga_paire.csv"

TUMORS = [
    "TCGA-BRCA", "TCGA-COAD", "TCGA-STAD", "TCGA-LGG", "TCGA-HNSC",
    "TCGA-SKCM", "TCGA-CESC", "TCGA-LUAD", "TCGA-PAAD"
]

# ---- tile npy root ----
CACHED_TILES_ROOT = "/mnt/10t/cached_tiles_npy"

# ---- model dirs (lowercase only) ----
MODEL_DIRS = {
    "conch_v15": "conch_v15",
    "virchow2": "virchow2",
    "ctranspath": "ctranspath",
    "midnight12k": "midnight12k",
    "phikon_v2": "phikon_v2",
    "resnet50": "resnet50",
    "uni_v2": "uni_v2",
}

# ---- output ----
OUTDIR = "./drug_results"
FIG_MAIN = os.path.join(OUTDIR, "figs_drug_response_main")
FIG_SUPP = os.path.join(OUTDIR, "figs_drug_response_supp")
FIGDIR_RAW = os.path.join(OUTDIR, "figs_resistance")

os.makedirs(OUTDIR, exist_ok=True)
os.makedirs(FIG_MAIN, exist_ok=True)
os.makedirs(FIG_SUPP, exist_ok=True)
os.makedirs(FIGDIR_RAW, exist_ok=True)

OUT_GRID   = os.path.join(OUTDIR, "resistance_topk_grid_cv_metrics.csv")
OUT_BEST   = os.path.join(OUTDIR, "resistance_best_by_tumor_model.csv")
OUT_EXCL   = os.path.join(OUTDIR, "excluded_log.tsv")
OUT_LABELS = os.path.join(OUTDIR, "patient_resistance_labels.tsv")

OUT_OOF_DIR = os.path.join(OUTDIR, "oof_best")
os.makedirs(OUT_OOF_DIR, exist_ok=True)

OUT_SUMMARY_MODEL = os.path.join(OUTDIR, "summary_by_model.tsv")
OUT_SUMMARY_TUMOR = os.path.join(OUTDIR, "summary_by_tumor.tsv")
OUT_RANK_TOPK     = os.path.join(OUTDIR, "ranked_topk_per_tumor_model.tsv")

print("Using device:", DEVICE)


# ============================================================
# LABEL: drug response → patient resistance (PD=1 else 0)
# ============================================================
POSITIVE_RESPONSES = {"complete response", "partial response", "stable disease"}
PROGRESSIVE = {"clinical progressive disease"}

def aggregate_resistance_by_patient(df: pd.DataFrame) -> pd.DataFrame:
    required = ["bcr_patient_barcode", "measure_of_response"]
    miss = [c for c in required if c not in df.columns]
    if miss:
        raise ValueError(f"drug_response_csv missing columns: {miss}")

    resp = df["measure_of_response"].astype(str).str.strip().str.lower()

    df0 = df.copy()
    df0["_is_pd"] = resp.isin({x.lower() for x in PROGRESSIVE}).astype(int)
    df0["_is_pos"] = resp.isin({x.lower() for x in POSITIVE_RESPONSES}).astype(int)

    g = df0.groupby("bcr_patient_barcode").agg(
        any_pd=("_is_pd", "max"),
        any_pos=("_is_pos", "max"),
        n_records=("measure_of_response", "size")
    ).reset_index()

    def label_row(r):
        if r["any_pd"] == 1:
            return 1
        if r["any_pd"] == 0 and r["any_pos"] == 1:
            return 0
        return np.nan

    g["resistant_label"] = g.apply(label_row, axis=1)
    g = g.rename(columns={"bcr_patient_barcode": "barcode"})
    return g[["barcode", "resistant_label", "n_records"]]


# ============================================================
# SAMPLE SHEET helpers
# ============================================================
def ensure_cols(samples_df: pd.DataFrame):
    df = samples_df.copy()
    df["pid"] = df["File Name"].astype(str).apply(lambda x: re.sub(r"\.svs$", "", x))
    df["case_id"] = df["pid"].astype(str).apply(lambda x: "-".join(x.split("-")[:3]))
    return df


# ============================================================
# IO: load tile npy
# ============================================================
def load_tile_npy(model_name: str, slide_id: str):
    folder = MODEL_DIRS[model_name]
    p = os.path.join(CACHED_TILES_ROOT, folder, f"{slide_id}.npy")
    if not os.path.exists(p):
        return None
    try:
        x = np.load(p)
        if x.ndim != 2:
            return None
        if x.shape[0] < 1 or x.shape[1] < 8:
            return None
        if np.any(~np.isfinite(x)):
            return None
        return x
    except Exception:
        return None


# ============================================================
# TILE -> SLIDE pooling
# ============================================================
def slide_pool(tile_feats: np.ndarray, percentile=90):
    mu = tile_feats.mean(axis=0)
    pp = np.percentile(tile_feats, percentile, axis=0)
    mx = tile_feats.max(axis=0)
    return np.concatenate([mu, pp, mx], axis=0)


# ============================================================
# BUILD patient slide bags
# bag: (n_slides, F), label: y, and n_slides
# ============================================================
def build_patient_slide_bags_for_resistance(samples_df: pd.DataFrame, resp_map: dict, model_name: str, percentile=90):
    bags, ys, case_ids, n_slides_list = [], [], [], []
    missing_pat_label = 0
    missing_slide_npy = 0

    for case_id, g in samples_df.groupby("case_id"):
        y = resp_map.get(case_id, np.nan)
        if pd.isna(y):
            missing_pat_label += 1
            continue

        slide_vecs = []
        for pid in g["pid"].tolist():
            tile = load_tile_npy(model_name, pid)
            if tile is None:
                missing_slide_npy += 1
                continue
            slide_vecs.append(slide_pool(tile, percentile=percentile))

        if len(slide_vecs) == 0:
            continue

        bags.append(np.stack(slide_vecs, axis=0))
        ys.append(int(y))
        case_ids.append(case_id)
        n_slides_list.append(len(slide_vecs))

    return (
        bags,
        np.array(ys, dtype=int),
        case_ids,
        np.array(n_slides_list, dtype=int),
        missing_pat_label,
        missing_slide_npy,
    )


def pad_slide_bags(bags_list):
    N = len(bags_list)
    F = bags_list[0].shape[1]
    Smax = max(b.shape[0] for b in bags_list)

    X = np.zeros((N, Smax, F), dtype=np.float32)
    M = np.zeros((N, Smax), dtype=np.float32)

    for i, b in enumerate(bags_list):
        s = b.shape[0]
        X[i, :s] = b.astype(np.float32)
        M[i, :s] = 1.0

    return X, M


# ============================================================
# Model: slide MLP -> slide logit -> TOPK mean -> patient logit
# ============================================================
class SlideTopKClassifier(nn.Module):
    def __init__(self, in_dim, hidden=(256, 128, 64), dropout=0.2, topk=5):
        super().__init__()
        self.topk = topk
        layers = []
        d = in_dim
        for h in hidden:
            layers += [nn.Linear(d, h), nn.ReLU(), nn.Dropout(dropout)]
            d = h
        self.backbone = nn.Sequential(*layers)
        self.slide_head = nn.Linear(d, 1)

        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, X_pad, mask):
        N, S, F = X_pad.shape
        x = X_pad.reshape(N * S, F)
        h = self.backbone(x)
        slide_logit = self.slide_head(h).reshape(N, S)

        slide_logit = slide_logit.masked_fill(mask == 0, float("-inf"))

        k = min(self.topk, S)
        topk_vals, _ = torch.topk(slide_logit, k=k, dim=1)

        topk_vals = torch.where(torch.isfinite(topk_vals), topk_vals, torch.zeros_like(topk_vals))

        valid_counts = mask.sum(dim=1)
        k_eff = torch.clamp(valid_counts, min=1.0, max=float(self.topk))

        patient_logit = topk_vals.sum(dim=1) / k_eff
        return patient_logit


# ============================================================
# TRAIN + metrics
# ============================================================
@torch.no_grad()
def eval_metrics_from_logits(logits_np, y_true_np):
    prob = 1.0 / (1.0 + np.exp(-logits_np))

    auroc = np.nan
    auprc = np.nan
    if len(np.unique(y_true_np)) >= 2:
        auroc = roc_auc_score(y_true_np, prob)
        auprc = average_precision_score(y_true_np, prob)

    pred = (prob >= 0.5).astype(int)
    acc = accuracy_score(y_true_np, pred)
    bacc = balanced_accuracy_score(y_true_np, pred)

    return {
        "AUROC": float(auroc) if not np.isnan(auroc) else np.nan,
        "AUPRC": float(auprc) if not np.isnan(auprc) else np.nan,
        "ACC": float(acc),
        "BACC": float(bacc),
    }


@torch.no_grad()
def eval_metrics(model, X_t, M_t, y_true_np):
    model.eval()
    logits = model(X_t, M_t).detach().cpu().numpy()
    return eval_metrics_from_logits(logits, y_true_np)


def train_fullbatch_one_fold(Xtr, Mtr, ytr, Xva, Mva, yva, topk=5):
    Xtr_t = torch.tensor(Xtr, dtype=torch.float32, device=DEVICE)
    Mtr_t = torch.tensor(Mtr, dtype=torch.float32, device=DEVICE)
    ytr_t = torch.tensor(ytr, dtype=torch.float32, device=DEVICE)

    Xva_t = torch.tensor(Xva, dtype=torch.float32, device=DEVICE)
    Mva_t = torch.tensor(Mva, dtype=torch.float32, device=DEVICE)

    model = SlideTopKClassifier(in_dim=Xtr.shape[2], dropout=DROPOUT, topk=topk).to(DEVICE)
    opt = optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)

    pos = max(1, int(np.sum(ytr == 1)))
    neg = max(1, int(np.sum(ytr == 0)))
    pos_weight = torch.tensor([neg / pos], dtype=torch.float32, device=DEVICE)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    best = -1
    best_state = None
    patience = 0

    for epoch in range(1, EPOCHS + 1):
        model.train()
        opt.zero_grad()

        logits = model(Xtr_t, Mtr_t)
        loss = criterion(logits, ytr_t)

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP_GRAD)
        opt.step()

        met = eval_metrics(model, Xva_t, Mva_t, yva)
        auroc = met["AUROC"]
        score = auroc if not np.isnan(auroc) else met["BACC"]

        if score > best:
            best = score
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            patience = 0
        else:
            patience += 1

        if epoch % 25 == 0:
            print(f"         Epoch {epoch:4d}: AUROC={met['AUROC']:.4f}  AUPRC={met['AUPRC']:.4f}  BACC={met['BACC']:.4f}")

        if patience >= PATIENCE:
            break

    if best_state is not None:
        model.load_state_dict(best_state)

    met = eval_metrics(model, Xva_t, Mva_t, yva)
    return met


def run_cv_topk_fullbatch(bags, y, topk=5):
    N = len(bags)
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)

    fold_metrics = []

    for fi, (tr_idx, va_idx) in enumerate(skf.split(np.zeros(N), y), start=1):
        Xtr_flat = np.concatenate([bags[i] for i in tr_idx], axis=0)
        scaler = StandardScaler().fit(Xtr_flat)

        bags_tr = [scaler.transform(bags[i]) for i in tr_idx]
        bags_va = [scaler.transform(bags[i]) for i in va_idx]

        Xtr, Mtr = pad_slide_bags(bags_tr)
        Xva, Mva = pad_slide_bags(bags_va)

        ytr = y[tr_idx]
        yva = y[va_idx]

        met = train_fullbatch_one_fold(Xtr, Mtr, ytr, Xva, Mva, yva, topk=topk)
        fold_metrics.append(met)
        print(f"         Fold {fi}/{N_FOLDS}: AUROC={met['AUROC']:.4f}  AUPRC={met['AUPRC']:.4f}  BACC={met['BACC']:.4f}")

    dfm = pd.DataFrame(fold_metrics)
    out = {
        "AUROC_mean": float(dfm["AUROC"].mean(skipna=True)),
        "AUROC_std": float(dfm["AUROC"].std(skipna=True)),
        "AUPRC_mean": float(dfm["AUPRC"].mean(skipna=True)),
        "AUPRC_std": float(dfm["AUPRC"].std(skipna=True)),
        "BACC_mean": float(dfm["BACC"].mean(skipna=True)),
        "BACC_std": float(dfm["BACC"].std(skipna=True)),
        "ACC_mean": float(dfm["ACC"].mean(skipna=True)),
        "ACC_std": float(dfm["ACC"].std(skipna=True)),
        "fold_AUROC": ";".join([f"{x:.4f}" if not np.isnan(x) else "nan" for x in dfm["AUROC"].values]),
        "fold_AUPRC": ";".join([f"{x:.4f}" if not np.isnan(x) else "nan" for x in dfm["AUPRC"].values]),
        "fold_BACC": ";".join([f"{x:.4f}" for x in dfm["BACC"].values]),
    }
    return out


def run_cv_topk_fullbatch_with_oof(bags, y, case_ids, n_slides, topk=5):
    """
    Re-run CV and export out-of-fold probability per patient.
    """
    N = len(bags)
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)

    oof_prob = np.full(N, np.nan, dtype=float)
    fold_metrics = []

    for fi, (tr_idx, va_idx) in enumerate(skf.split(np.zeros(N), y), start=1):
        Xtr_flat = np.concatenate([bags[i] for i in tr_idx], axis=0)
        scaler = StandardScaler().fit(Xtr_flat)

        bags_tr = [scaler.transform(bags[i]) for i in tr_idx]
        bags_va = [scaler.transform(bags[i]) for i in va_idx]

        Xtr, Mtr = pad_slide_bags(bags_tr)
        Xva, Mva = pad_slide_bags(bags_va)

        ytr = y[tr_idx]
        yva = y[va_idx]

        # tensors
        Xtr_t = torch.tensor(Xtr, dtype=torch.float32, device=DEVICE)
        Mtr_t = torch.tensor(Mtr, dtype=torch.float32, device=DEVICE)
        ytr_t = torch.tensor(ytr, dtype=torch.float32, device=DEVICE)

        Xva_t = torch.tensor(Xva, dtype=torch.float32, device=DEVICE)
        Mva_t = torch.tensor(Mva, dtype=torch.float32, device=DEVICE)

        model = SlideTopKClassifier(in_dim=Xtr.shape[2], dropout=DROPOUT, topk=topk).to(DEVICE)
        opt = optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)

        pos = max(1, int(np.sum(ytr == 1)))
        neg = max(1, int(np.sum(ytr == 0)))
        pos_weight = torch.tensor([neg / pos], dtype=torch.float32, device=DEVICE)
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

        best = -1
        best_state = None
        patience = 0

        for epoch in range(1, EPOCHS + 1):
            model.train()
            opt.zero_grad()

            logits = model(Xtr_t, Mtr_t)
            loss = criterion(logits, ytr_t)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP_GRAD)
            opt.step()

            model.eval()
            with torch.no_grad():
                va_logits = model(Xva_t, Mva_t).detach().cpu().numpy()
            met = eval_metrics_from_logits(va_logits, yva)
            score = met["AUROC"] if not np.isnan(met["AUROC"]) else met["BACC"]

            if score > best:
                best = score
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                patience = 0
            else:
                patience += 1

            if patience >= PATIENCE:
                break

        if best_state is not None:
            model.load_state_dict(best_state)

        model.eval()
        with torch.no_grad():
            va_logits = model(Xva_t, Mva_t).detach().cpu().numpy()
            va_prob = 1.0 / (1.0 + np.exp(-va_logits))
        oof_prob[va_idx] = va_prob

        fold_metrics.append(eval_metrics_from_logits(va_logits, yva))
        print(f"         Fold {fi}/{N_FOLDS}: AUROC={fold_metrics[-1]['AUROC']:.4f}  AUPRC={fold_metrics[-1]['AUPRC']:.4f}  BACC={fold_metrics[-1]['BACC']:.4f}")

    dfm = pd.DataFrame(fold_metrics)
    met_out = {
        "AUROC_mean": float(dfm["AUROC"].mean(skipna=True)),
        "AUROC_std": float(dfm["AUROC"].std(skipna=True)),
        "AUPRC_mean": float(dfm["AUPRC"].mean(skipna=True)),
        "AUPRC_std": float(dfm["AUPRC"].std(skipna=True)),
        "BACC_mean": float(dfm["BACC"].mean(skipna=True)),
        "BACC_std": float(dfm["BACC"].std(skipna=True)),
        "ACC_mean": float(dfm["ACC"].mean(skipna=True)),
        "ACC_std": float(dfm["ACC"].std(skipna=True)),
    }

    oof_df = pd.DataFrame({
        "case_id": case_ids,
        "y_true": y.astype(int),
        "oof_prob": oof_prob,
        "n_slides": n_slides.astype(int),
    })
    return met_out, oof_df


# ============================================================
# PLOTTING
# ============================================================
def short_tumor(t):
    return str(t).replace("TCGA-", "")

def plot_A_bars_best(df_best, metric="AUROC_mean", out_png=None):
    tumors = sorted(df_best["Tumor"].unique().tolist())
    models = sorted(df_best["Model"].unique().tolist())

    ncol = 3
    nrow = int(np.ceil(len(tumors) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(18, 4.8 * nrow), squeeze=False)
    axes = axes.flatten()

    for i, tumor in enumerate(tumors):
        ax = axes[i]
        sub = df_best[df_best["Tumor"] == tumor].set_index("Model").reindex(models)
        y = sub[metric].values
        ax.bar(np.arange(len(models)), y)
        ax.set_xticks(np.arange(len(models)))
        ax.set_xticklabels(models, rotation=45, ha="right")
        ax.set_title(f"{short_tumor(tumor)} | {metric} (best TOPK)")
        ax.set_ylim(0, 1)
        ax.grid(True, axis="y", alpha=0.3)

    for j in range(len(tumors), len(axes)):
        fig.delaxes(axes[j])

    fig.tight_layout()
    if out_png:
        fig.savefig(out_png, dpi=200)
    plt.close(fig)

def plot_E_best_topk_heatmap(df_best, out_png=None):
    piv = df_best.pivot_table(index="Tumor", columns="Model", values="TOPK", aggfunc="first")
    piv = piv.loc[sorted(piv.index), sorted(piv.columns)]
    fig = plt.figure(figsize=(12, 5.5))
    ax = plt.gca()
    im = ax.imshow(piv.values, aspect="auto")
    ax.set_yticks(np.arange(piv.shape[0]))
    ax.set_yticklabels([short_tumor(x) for x in piv.index])
    ax.set_xticks(np.arange(piv.shape[1]))
    ax.set_xticklabels(piv.columns, rotation=45, ha="right")
    ax.set_title("Best TOPK per Tumor × Model")
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    if out_png:
        fig.savefig(out_png, dpi=200)
    plt.close(fig)

def plot_B_corr_heatmap(oof_all, out_png=None):
    tumors = sorted(oof_all["Tumor"].unique().tolist())
    models = sorted(oof_all["Model"].unique().tolist())
    R = np.full((len(tumors), len(models)), np.nan, dtype=float)

    for i, t in enumerate(tumors):
        for j, m in enumerate(models):
            sub = oof_all[(oof_all["Tumor"] == t) & (oof_all["Model"] == m)].dropna(subset=["oof_prob", "y_true"])
            if len(sub) < 10:
                continue
            y = sub["y_true"].astype(int).values
            p = sub["oof_prob"].astype(float).values
            if len(np.unique(y)) < 2:
                continue
            r, _ = pearsonr(p, y)
            R[i, j] = r

    fig = plt.figure(figsize=(12, 5.5))
    ax = plt.gca()
    im = ax.imshow(R, aspect="auto")
    ax.set_yticks(np.arange(len(tumors)))
    ax.set_yticklabels([short_tumor(x) for x in tumors])
    ax.set_xticks(np.arange(len(models)))
    ax.set_xticklabels(models, rotation=45, ha="right")
    ax.set_title("Correlation: OOF prob vs Resistance label | Tumor × Model")
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    if out_png:
        fig.savefig(out_png, dpi=200)
    plt.close(fig)

def plot_C_subgroup_nslides(oof_all, tumor="TCGA-LUAD", out_png=None, out_png_auprc_heatmap=None):
    sub0 = oof_all[oof_all["Tumor"] == tumor].dropna(subset=["oof_prob", "y_true", "n_slides"]).copy()
    if sub0.empty:
        return
    med = float(np.nanmedian(sub0["n_slides"].values))
    sub0["bag_group"] = np.where(sub0["n_slides"] >= med, "High_slides", "Low_slides")

    models = sorted(sub0["Model"].unique().tolist())
    groups = ["Low_slides", "High_slides"]

    AUROC = np.full((len(groups), len(models)), np.nan)
    AUPRC = np.full((len(groups), len(models)), np.nan)

    for gi, g in enumerate(groups):
        for mi, m in enumerate(models):
            s = sub0[(sub0["bag_group"] == g) & (sub0["Model"] == m)]
            y = s["y_true"].astype(int).values
            p = s["oof_prob"].astype(float).values
            if len(s) < 10 or len(np.unique(y)) < 2:
                continue
            AUROC[gi, mi] = roc_auc_score(y, p)
            AUPRC[gi, mi] = average_precision_score(y, p)

    # AUROC bar
    x = np.arange(len(models))
    w = 0.35
    fig = plt.figure(figsize=(12, 4.8))
    ax = plt.gca()
    ax.bar(x - w / 2, AUROC[0], width=w, label="Low #slides (AUROC)")
    ax.bar(x + w / 2, AUROC[1], width=w, label="High #slides (AUROC)")
    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=45, ha="right")
    ax.set_ylim(0, 1)
    ax.set_title(f"{short_tumor(tumor)} Subgroup: bag size (n_slides) High vs Low | AUROC (OOF)")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    if out_png:
        fig.savefig(out_png, dpi=200)
    plt.close(fig)

    # AUPRC heatmap (supplementary)
    if out_png_auprc_heatmap:
        fig = plt.figure(figsize=(12, 3.6))
        ax = plt.gca()
        im = ax.imshow(AUPRC, aspect="auto")
        ax.set_yticks([0, 1])
        ax.set_yticklabels(groups)
        ax.set_xticks(np.arange(len(models)))
        ax.set_xticklabels(models, rotation=45, ha="right")
        ax.set_title(f"{short_tumor(tumor)} bag-size subgroup | AUPRC (OOF)")
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        fig.tight_layout()
        fig.savefig(out_png_auprc_heatmap, dpi=200)
        plt.close(fig)

def plot_D_topk_curve(df_grid, tumor="TCGA-LUAD", out_png=None):
    sub = df_grid[df_grid["Tumor"] == tumor].copy()
    if sub.empty:
        return
    best = sub.groupby("Model")["AUROC_mean"].max().sort_values(ascending=False)
    models_keep = best.index[:2].tolist()

    fig = plt.figure(figsize=(8.5, 5.2))
    ax = plt.gca()
    for m in models_keep:
        s = sub[sub["Model"] == m].sort_values("TOPK")
        ax.plot(s["TOPK"].values, s["AUROC_mean"].values, marker="o", label=m)
    ax.set_title(f"{short_tumor(tumor)} | AUROC_mean vs TOPK (Top2 models)")
    ax.set_xlabel("TOPK")
    ax.set_ylabel("AUROC_mean")
    ax.set_ylim(0, 1)
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    if out_png:
        fig.savefig(out_png, dpi=200)
    plt.close(fig)

def plot_S_boxplot_grid_by_topk(df_grid, metric="AUROC_mean", out_png=None):
    ks = sorted(df_grid["TOPK"].unique().tolist())
    tumors = [t for t in TUMORS if t in df_grid["Tumor"].unique()]
    ncol = 2
    nrow = int(math.ceil(len(ks) / ncol))

    fig, axes = plt.subplots(nrow, ncol, figsize=(14, 5 * nrow), squeeze=False)
    axes = axes.flatten()

    for idx, k in enumerate(ks):
        ax = axes[idx]
        sub = df_grid[df_grid["TOPK"] == k].copy()

        data = []
        labels = []
        for tumor in tumors:
            vals = sub.loc[sub["Tumor"] == tumor, metric].dropna().values
            data.append(vals)
            labels.append(short_tumor(tumor))

        ax.boxplot(data, labels=labels, showfliers=False)
        ax.set_title(f"{metric} across Models per Cancer (TOPK={k})")
        ax.set_ylabel(metric)
        ax.grid(True, axis="y", alpha=0.3)
        ax.tick_params(axis="x", rotation=45)

    for j in range(len(ks), len(axes)):
        fig.delaxes(axes[j])

    fig.tight_layout()
    if out_png:
        fig.savefig(out_png, dpi=200)
    plt.close(fig)


# ============================================================
# MAIN
# ============================================================
def main():
    excluded = []
    results = []

    print("Loading sample sheet...")
    samples = pd.read_table(sample_sheet)[["File ID", "File Name", "Project ID"]].copy()
    samples = ensure_cols(samples)

    print("Loading drug response...")
    drug = pd.read_csv(drug_response_csv)
    print("\nColumns:", list(drug.columns))

    # patient-level resistance labels
    patient_labels = aggregate_resistance_by_patient(drug).dropna(subset=["resistant_label"]).copy()
    print("\n[Drug→Resistance aggregation]")
    print("  patients total:", len(patient_labels))
    print("  resistant=1   :", int((patient_labels["resistant_label"] == 1).sum()))
    print("  non-res=0     :", int((patient_labels["resistant_label"] == 0).sum()))
    print("  resistant rate:", float((patient_labels["resistant_label"] == 1).mean()))
    patient_labels.to_csv(OUT_LABELS, sep="\t", index=False)
    print("✅ Saved patient labels:", OUT_LABELS)

    # map: case_id -> label
    resp_map = dict(zip(patient_labels["barcode"], patient_labels["resistant_label"].astype(int)))

    # ============================================================
    # GRID RUN: Tumor × Model × TOPK
    # ============================================================
    for tumor in TUMORS:
        tumor_samples = samples[samples["Project ID"] == tumor].copy()
        tumor_cases = tumor_samples["case_id"].drop_duplicates()

        y_series = pd.Series([resp_map.get(cid, np.nan) for cid in tumor_cases], name="y")
        labeled = y_series.dropna().astype(int)

        n_lab = int(labeled.shape[0])
        n_pos = int((labeled == 1).sum())
        n_neg = int((labeled == 0).sum())

        print("\n" + "=" * 95)
        print(f"Tumor: {tumor} | labeled patients={n_lab} | resistant(1)={n_pos} | non-res(0)={n_neg}")
        print("=" * 95)

        if (n_lab < MIN_LABELED_PATIENTS) or (n_pos < MIN_POS) or (n_neg < MIN_NEG):
            reason = f"skip tumor: need labeled>= {MIN_LABELED_PATIENTS}, pos/neg >= {MIN_POS}/{MIN_NEG}"
            excluded.append({
                "Tumor": tumor, "Model": "ALL", "TOPK": "ALL", "Reason": reason,
                "n_labeled": n_lab, "n_pos": n_pos, "n_neg": n_neg
            })
            print("❌", reason)
            continue

        for model_name in MODEL_DIRS.keys():
            model_dir = os.path.join(CACHED_TILES_ROOT, MODEL_DIRS[model_name])
            if not os.path.isdir(model_dir):
                reason = f"missing model dir: {model_dir}"
                excluded.append({
                    "Tumor": tumor, "Model": model_name, "TOPK": "ALL", "Reason": reason,
                    "n_labeled": n_lab, "n_pos": n_pos, "n_neg": n_neg
                })
                print("  ->", model_name, "❌", reason)
                continue

            print(f"\n  -> Build bags once: {tumor} | {model_name}")
            bags, y, case_ids, n_slides, miss_label, miss_npy = build_patient_slide_bags_for_resistance(
                samples_df=tumor_samples[["pid", "case_id"]],
                resp_map=resp_map,
                model_name=model_name,
                percentile=90
            )

            if len(bags) < MIN_LABELED_PATIENTS:
                reason = f"too few usable patients after join: {len(bags)} (missing_label={miss_label}, missing_npy={miss_npy})"
                excluded.append({
                    "Tumor": tumor, "Model": model_name, "TOPK": "ALL", "Reason": reason,
                    "n_labeled": len(bags), "n_pos": int((y == 1).sum()), "n_neg": int((y == 0).sum())
                })
                print("     ❌", reason)
                continue

            if int((y == 1).sum()) < MIN_POS or int((y == 0).sum()) < MIN_NEG:
                reason = f"class imbalance after join: pos={int((y==1).sum())}, neg={int((y==0).sum())}"
                excluded.append({
                    "Tumor": tumor, "Model": model_name, "TOPK": "ALL", "Reason": reason,
                    "n_labeled": len(bags), "n_pos": int((y == 1).sum()), "n_neg": int((y == 0).sum())
                })
                print("     ❌", reason)
                continue

            for topk in TOPK_LIST:
                print(f"     >>> Run TOPK={topk}")
                met = run_cv_topk_fullbatch(bags, y, topk=topk)
                row = {
                    "Task": "DrugResistance",
                    "Tumor": tumor,
                    "Model": model_name,
                    "TOPK": int(topk),
                    "N_patients": int(len(bags)),
                    "N_pos": int((y == 1).sum()),
                    "N_neg": int((y == 0).sum()),
                }
                row.update(met)
                results.append(row)

                # incremental save
                pd.DataFrame(results).to_csv(OUT_GRID, index=False)

    if len(excluded) > 0:
        pd.DataFrame(excluded).to_csv(OUT_EXCL, sep="\t", index=False)
        print("\n✅ Saved excluded log:", OUT_EXCL)

    if len(results) == 0:
        print("\n❌ No results.")
        return

    df_grid = pd.DataFrame(results)
    df_grid.to_csv(OUT_GRID, index=False)
    print("\n✅ Saved grid metrics:", OUT_GRID)

    # ============================================================
    # BEST TOPK per Tumor×Model
    # ============================================================
    best_rows = []
    rank_rows = []

    for (tumor, model), sub in df_grid.groupby(["Tumor", "Model"]):
        sub2 = sub.dropna(subset=["AUROC_mean"]).copy()
        if len(sub2) == 0:
            continue

        # ranked TOPKs (for full "整理")
        sub_rank = sub2.sort_values(["AUROC_mean", "AUPRC_mean"], ascending=False).copy()
        sub_rank["rank"] = np.arange(1, len(sub_rank) + 1)
        rank_rows.append(sub_rank)

        # best
        r = sub2.loc[sub2["AUROC_mean"].idxmax()]
        best_rows.append(r)

    df_best = pd.DataFrame(best_rows).reset_index(drop=True)
    df_best.to_csv(OUT_BEST, index=False)
    print("✅ Saved best table:", OUT_BEST)

    if rank_rows:
        df_rank = pd.concat(rank_rows, ignore_index=True)
        df_rank.to_csv(OUT_RANK_TOPK, sep="\t", index=False)
        print("✅ Saved TOPK ranking table:", OUT_RANK_TOPK)

    # ============================================================
    # OOF EXPORT for BEST TOPK per Tumor×Model (for correlation/subgroups)
    # ============================================================
    print("\n" + "=" * 95)
    print("Export OOF predictions for BEST TOPK per Tumor×Model ...")
    print("=" * 95)

    oof_all = []

    for _, r in df_best.iterrows():
        tumor = r["Tumor"]
        model_name = r["Model"]
        best_topk = int(r["TOPK"])

        tumor_samples = samples[samples["Project ID"] == tumor].copy()

        print(f"\n[OOF] {tumor} | {model_name} | best TOPK={best_topk}")
        bags, y, case_ids, n_slides, miss_label, miss_npy = build_patient_slide_bags_for_resistance(
            samples_df=tumor_samples[["pid", "case_id"]],
            resp_map=resp_map,
            model_name=model_name,
            percentile=90
        )

        if len(bags) < MIN_LABELED_PATIENTS:
            print(f"   -> skip OOF (too few patients after join): {len(bags)}")
            continue

        met_oof, oof_df = run_cv_topk_fullbatch_with_oof(bags, y, case_ids, n_slides, topk=best_topk)
        oof_df["Tumor"] = tumor
        oof_df["Model"] = model_name
        oof_df["TOPK"] = best_topk

        out_oof = os.path.join(OUT_OOF_DIR, f"OOF_{tumor}_{model_name}_TOPK{best_topk}.tsv")
        oof_df.to_csv(out_oof, sep="\t", index=False)
        print("   ✅ Saved:", out_oof)

        oof_all.append(oof_df)

    oof_all_df = pd.concat(oof_all, ignore_index=True) if oof_all else pd.DataFrame()

    # ============================================================
    # AUTO SUMMARIES (整理)
    # ============================================================
    # Model-level summary across tumors (best TOPK)
    if not df_best.empty:
        msum = df_best.groupby("Model").agg(
            tumors_used=("Tumor", "nunique"),
            AUROC_mean_avg=("AUROC_mean", "mean"),
            AUROC_mean_std_across_tumors=("AUROC_mean", "std"),
            AUPRC_mean_avg=("AUPRC_mean", "mean"),
            AUPRC_mean_std_across_tumors=("AUPRC_mean", "std"),
            BACC_mean_avg=("BACC_mean", "mean"),
        ).reset_index().sort_values("AUROC_mean_avg", ascending=False)
        msum.to_csv(OUT_SUMMARY_MODEL, sep="\t", index=False)
        print("✅ Saved model summary:", OUT_SUMMARY_MODEL)

        tsum = df_best.groupby("Tumor").agg(
            models_used=("Model", "nunique"),
            AUROC_mean_avg=("AUROC_mean", "mean"),
            AUROC_mean_std_across_models=("AUROC_mean", "std"),
            AUPRC_mean_avg=("AUPRC_mean", "mean"),
            AUPRC_mean_std_across_models=("AUPRC_mean", "std"),
            BACC_mean_avg=("BACC_mean", "mean"),
        ).reset_index().sort_values("AUROC_mean_avg", ascending=False)
        tsum.to_csv(OUT_SUMMARY_TUMOR, sep="\t", index=False)
        print("✅ Saved tumor summary:", OUT_SUMMARY_TUMOR)

    # ============================================================
    # FIGURES
    # ============================================================
    # (S) Boxplot grid by TOPK
    outS = os.path.join(FIG_SUPP, "S_boxplot_grid_by_topk_AUROC.png")
    plot_S_boxplot_grid_by_topk(df_grid, metric="AUROC_mean", out_png=outS)
    print("✅ Saved supplementary boxplot:", outS)

    # (A) AUROC/AUPRC bars (best TOPK)
    plot_A_bars_best(df_best, metric="AUROC_mean", out_png=os.path.join(FIG_MAIN, "A_AUROC_bar_bestTOPK.png"))
    plot_A_bars_best(df_best, metric="AUPRC_mean", out_png=os.path.join(FIG_MAIN, "A2_AUPRC_bar_bestTOPK.png"))
    print("✅ Saved main A figures.")

    # (E) best TOPK heatmap
    plot_E_best_topk_heatmap(df_best, out_png=os.path.join(FIG_SUPP, "E_bestTOPK_heatmap.png"))
    print("✅ Saved heatmap E.")

    # (B) correlation heatmap (OOF prob vs label)
    if not oof_all_df.empty:
        plot_B_corr_heatmap(oof_all_df, out_png=os.path.join(FIG_MAIN, "B_corr_heatmap.png"))
        print("✅ Saved main B correlation heatmap.")

        # (C) subgroup example (LUAD bag size)
        plot_C_subgroup_nslides(
            oof_all_df,
            tumor="TCGA-LUAD",
            out_png=os.path.join(FIG_MAIN, "C_LUAD_nslides_AUROC_bar.png"),
            out_png_auprc_heatmap=os.path.join(FIG_SUPP, "C2_LUAD_nslides_AUPRC_heatmap.png"),
        )
        print("✅ Saved subgroup C (if LUAD OOF exists).")
    else:
        print("⚠️ No OOF data to plot (B)(C).")

    # (D) TOPK sensitivity curve (LUAD top2 models)
    plot_D_topk_curve(df_grid, tumor="TCGA-LUAD", out_png=os.path.join(FIG_MAIN, "D_LUAD_TOPK_curve.png"))
    print("✅ Saved main D TOPK curve (if LUAD exists).")

    # ============================================================
    # PRINT QUICK SUMMARY
    # ============================================================
    print("\n" + "=" * 95)
    print("SUMMARY: AUROC_mean (best TOPK) per Tumor×Model")
    print("=" * 95)
    piv = df_best.pivot_table(index="Tumor", columns="Model", values="AUROC_mean", aggfunc="mean")
    print(piv.round(4).to_string())

    print("\n✅ DONE.")
    print("Outputs:")
    print("  - Grid metrics:", OUT_GRID)
    print("  - Best table  :", OUT_BEST)
    print("  - OOF dir     :", OUT_OOF_DIR)
    print("  - Summaries   :", OUT_SUMMARY_MODEL, OUT_SUMMARY_TUMOR)
    print("  - Figures     :", FIG_MAIN, FIG_SUPP)


if __name__ == "__main__":
    main()


# In[ ]:





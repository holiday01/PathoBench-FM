#!/usr/bin/env python
# coding: utf-8

# In[1]:


#!/usr/bin/env python3
# -*- coding: utf-8 -*-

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

import matplotlib.pyplot as plt


# ============================================================
# CONFIG
# ============================================================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
RANDOM_STATE = 42
N_FOLDS = 5

# --- training ---
LR = 2e-4
WEIGHT_DECAY = 1e-4
EPOCHS = 300
PATIENCE = 30
CLIP_GRAD = 1.0

# --- top-k grid ---
TOPK_LIST = [10, 20, 30, 40, 50]     # ✅ 你要掃的 topk（可自行改）
DROPOUT = 0.2

# --- data filters ---
MIN_SURV_PATIENTS = 80
MIN_EVENTS = 20

# --- data paths ---
sample_sheet = "/home/holiday01/foundation/trident/gdc_sample_sheet_merged.tsv"
clinical_csv = "/home/holiday01/foundation/trident/TCGA_9cancer_clinical_survival.csv"

TUMORS = [
    "TCGA-BRCA","TCGA-COAD","TCGA-STAD","TCGA-LGG","TCGA-HNSC",
    "TCGA-SKCM","TCGA-CESC","TCGA-LUAD","TCGA-PAAD"
]

# ✅ tile npy 根目錄
CACHED_TILES_ROOT = "/mnt/10t/cached_tiles_npy"

# ✅ 只用小寫資料夾
MODEL_DIRS = {
    "conch_v15": "conch_v15",
    "virchow2": "virchow2",
    "ctranspath": "ctranspath",
    "midnight12k": "midnight12k",
    "phikon_v2": "phikon_v2",
    "resnet50": "resnet50",
    "uni_v2": "uni_v2",
}

# ✅ output root (你指定)
OUTDIR = "./survival_fullbatch_results"
FIGDIR = os.path.join(OUTDIR, "figs")
os.makedirs(OUTDIR, exist_ok=True)
os.makedirs(FIGDIR, exist_ok=True)

OUTCSV_GRID = os.path.join(OUTDIR, "pan_cancer_topk_grid_fullbatch_cindex.csv")
OUTCSV_BEST = os.path.join(OUTDIR, "pan_cancer_topk_best_by_tumor_model.csv")

print("Using device:", DEVICE)


# ============================================================
# UTIL
# ============================================================
def pick_first_existing(candidates, cols):
    for c in candidates:
        if c in cols:
            return c
    return None

def ensure_cols(samples_df: pd.DataFrame):
    samples_df = samples_df.copy()
    samples_df["pid"] = samples_df["File Name"].astype(str).apply(lambda x: re.sub(r"\.svs$", "", x))
    samples_df["case_id"] = samples_df["pid"].astype(str).apply(lambda x: "-".join(x.split("-")[:3]))
    return samples_df

def _to_numeric_safe(s: pd.Series):
    return pd.to_numeric(s, errors="coerce")

def _to_event_binary_from_any(s: pd.Series):
    sn = pd.to_numeric(s, errors="coerce")
    if sn.notna().mean() > 0.8:
        v = sn.where(sn.isin([0, 1]), np.nan)
        if v.notna().sum() > 0:
            return v

    st = s.astype(str).str.strip().str.lower()

    def map_one(x):
        if "dead" in x or "deceas" in x or "died" in x:
            return 1
        if "alive" in x or "living" in x:
            return 0
        if x in ("1", "true", "yes"):
            return 1
        if x in ("0", "false", "no"):
            return 0
        return np.nan

    return st.map(map_one)

def build_case2surv(clinical_df: pd.DataFrame):
    df = clinical_df.copy()
    df["submitter_id"] = df["submitter_id"].astype(str).str.strip()

    TIME_COL = pick_first_existing(["OS_time", "os_time", "OS", "OS_MONTHS"], df.columns)
    if TIME_COL is None:
        raise ValueError("Cannot find OS_time column in clinical CSV.")
    df["_T"] = _to_numeric_safe(df[TIME_COL])

    cand_event = pick_first_existing(["OS_event_from_status", "OS_event", "os_event", "OS_event_derived"], df.columns)
    if cand_event is not None:
        df["_E"] = _to_event_binary_from_any(df[cand_event])
        EVENT_COL_USED = cand_event
    else:
        status_col = pick_first_existing(["OS_status", "vital_status", "Vital_Status"], df.columns)
        if status_col is None:
            raise ValueError("Cannot find any event/status column for OS event.")
        df["_E"] = _to_event_binary_from_any(df[status_col])
        EVENT_COL_USED = status_col

    print("\n[build_case2surv] QC:")
    print("  TIME_COL =", TIME_COL)
    print("  EVENT_COL_USED =", EVENT_COL_USED)
    print("  T non-NA:", int(df["_T"].notna().sum()))
    print("  E non-NA:", int(df["_E"].notna().sum()))
    print("  both ok :", int((df["_T"].notna() & df["_E"].notna()).sum()))
    print("  EVENT binary counts:", df["_E"].value_counts(dropna=False).to_dict())

    keep = df[df["_T"].notna() & df["_E"].notna()][["submitter_id", "_T", "_E"]].copy()
    case2surv = dict(zip(keep["submitter_id"], zip(keep["_T"].astype(float), keep["_E"].astype(float))))
    return case2surv, TIME_COL, EVENT_COL_USED


# ============================================================
# IO: LOAD tile npy (N_tiles, D)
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
# 你目前: mean + p90 + max
# 如果要提升：把 p90 改 p95 常常會更好（可自行試）
# ============================================================
def slide_pool(tile_feats: np.ndarray, percentile=90):
    mu = tile_feats.mean(axis=0)
    pp = np.percentile(tile_feats, percentile, axis=0)
    mx = tile_feats.max(axis=0)
    return np.concatenate([mu, pp, mx], axis=0)


# ============================================================
# BUILD patient slide bags (read once per tumor-model)
# patient bag = (n_slides, F) where F = 3D
# ============================================================
def build_patient_slide_bags(samples_df: pd.DataFrame, case2surv: dict, model_name: str, percentile=90):
    bags, Ts, Es, case_ids = [], [], [], []

    for case_id, g in samples_df.groupby("case_id"):
        if case_id not in case2surv:
            continue
        T, E = case2surv[case_id]
        if pd.isna(T) or pd.isna(E):
            continue

        slide_vecs = []
        for pid in g["pid"].tolist():
            tile = load_tile_npy(model_name, pid)
            if tile is None:
                continue
            slide_vecs.append(slide_pool(tile, percentile=percentile))

        if len(slide_vecs) == 0:
            continue

        bags.append(np.stack(slide_vecs, axis=0))   # (Si, F)
        Ts.append(float(T))
        Es.append(float(E))
        case_ids.append(case_id)

    if len(bags) == 0:
        return [], np.array([]), np.array([]), []

    return bags, np.array(Ts, dtype=float), np.array(Es, dtype=float), case_ids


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
# COX loss (FULL BATCH)
# ============================================================
def cox_ph_loss_fullbatch(risk, time, event):
    order = torch.argsort(time, descending=True)
    risk = risk[order]
    event = event[order]

    log_cum = torch.logcumsumexp(risk, dim=0)
    neg_ll = -(event * (risk - log_cum)).sum() / (event.sum() + 1e-9)
    return neg_ll


# ============================================================
# C-INDEX (numpy)
# ============================================================
def c_index(times, events, scores):
    n = 0
    n_correct = 0
    n_tied = 0
    for i in range(len(times)):
        for j in range(i + 1, len(times)):
            if times[i] == times[j]:
                continue
            if events[i] == 1 and times[i] < times[j]:
                n += 1
                if scores[i] > scores[j]:
                    n_correct += 1
                elif scores[i] == scores[j]:
                    n_tied += 1
            elif events[j] == 1 and times[j] < times[i]:
                n += 1
                if scores[j] > scores[i]:
                    n_correct += 1
                elif scores[i] == scores[j]:
                    n_tied += 1
    if n == 0:
        return 0.5
    return (n_correct + 0.5 * n_tied) / n


# ============================================================
# Model: slide MLP -> slide risk -> TOPK mean -> patient risk
# ============================================================
class SlideTopKDeepSurv(nn.Module):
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
        slide_risk = self.slide_head(h).reshape(N, S)

        slide_risk = slide_risk.masked_fill(mask == 0, float("-inf"))

        k = min(self.topk, S)
        topk_vals, _ = torch.topk(slide_risk, k=k, dim=1)

        topk_vals = torch.where(torch.isfinite(topk_vals), topk_vals, torch.zeros_like(topk_vals))

        valid_counts = mask.sum(dim=1)
        k_eff = torch.clamp(valid_counts, min=1.0, max=float(self.topk))

        risk_patient = topk_vals.sum(dim=1) / k_eff
        return risk_patient


# ============================================================
# TRAIN one fold (FULL BATCH on train)
# ============================================================
@torch.no_grad()
def eval_fold(model, Xva_t, Mva_t, Tva, Eva):
    model.eval()
    risk = model(Xva_t, Mva_t).detach().cpu().numpy()
    return c_index(Tva, Eva, risk)

def train_fullbatch_one_fold(Xtr, Mtr, Ttr, Etr, Xva, Mva, Tva, Eva, topk=5):
    Xtr_t = torch.tensor(Xtr, dtype=torch.float32, device=DEVICE)
    Mtr_t = torch.tensor(Mtr, dtype=torch.float32, device=DEVICE)
    Ttr_t = torch.tensor(Ttr, dtype=torch.float32, device=DEVICE)
    Etr_t = torch.tensor(Etr, dtype=torch.float32, device=DEVICE)

    Xva_t = torch.tensor(Xva, dtype=torch.float32, device=DEVICE)
    Mva_t = torch.tensor(Mva, dtype=torch.float32, device=DEVICE)

    model = SlideTopKDeepSurv(in_dim=Xtr.shape[2], dropout=DROPOUT, topk=topk).to(DEVICE)
    opt = optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)

    best_ci = -1
    best_state = None
    patience = 0

    for epoch in range(1, EPOCHS + 1):
        model.train()
        opt.zero_grad()

        risk = model(Xtr_t, Mtr_t)

        # risk normalization (stabilize Cox)
        risk = (risk - risk.mean()) / (risk.std() + 1e-6)

        loss = cox_ph_loss_fullbatch(risk, Ttr_t, Etr_t) + 1e-4 * (risk**2).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP_GRAD)
        opt.step()

        ci = eval_fold(model, Xva_t, Mva_t, Tva, Eva)

        if ci > best_ci:
            best_ci = ci
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            patience = 0
        else:
            patience += 1

        if epoch % 20 == 0:
            print(f"         Epoch {epoch:4d}: val c-index = {ci:.4f}")

        if patience >= PATIENCE:
            break

    if best_state is not None:
        model.load_state_dict(best_state)

    return best_ci


# ============================================================
# 5-fold CV
# IMPORTANT: scaler fit on TRAIN slides only (avoid leakage)
# ============================================================
def run_cv_topk_fullbatch(bags, T, E, topk=5):
    N = len(bags)
    y_strat = E.astype(int)

    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    fold_cis = []

    for fi, (tr_idx, va_idx) in enumerate(skf.split(np.zeros(N), y_strat), start=1):
        Xtr_flat = np.concatenate([bags[i] for i in tr_idx], axis=0)
        scaler = StandardScaler().fit(Xtr_flat)

        bags_tr = [scaler.transform(bags[i]) for i in tr_idx]
        bags_va = [scaler.transform(bags[i]) for i in va_idx]

        Xtr, Mtr = pad_slide_bags(bags_tr)
        Xva, Mva = pad_slide_bags(bags_va)

        Ttr, Etr = T[tr_idx], E[tr_idx]
        Tva, Eva = T[va_idx], E[va_idx]

        best_ci = train_fullbatch_one_fold(Xtr, Mtr, Ttr, Etr, Xva, Mva, Tva, Eva, topk=topk)
        fold_cis.append(best_ci)
        print(f"         Fold {fi}/{N_FOLDS}: val c-index = {best_ci:.4f}")

    fold_cis = np.array(fold_cis, dtype=float)
    return float(fold_cis.mean()), float(fold_cis.std()), fold_cis


# ============================================================
# PLOTTING
# ============================================================
def _save_heatmap(matrix_df, out_png, title, fmt=".3f", cmap="viridis"):
    data = matrix_df.values.astype(float)

    fig, ax = plt.subplots(figsize=(1.2*len(matrix_df.columns)+4, 0.6*len(matrix_df.index)+3))
    im = ax.imshow(data, aspect="auto")

    ax.set_xticks(np.arange(len(matrix_df.columns)))
    ax.set_xticklabels(matrix_df.columns, rotation=45, ha="right")
    ax.set_yticks(np.arange(len(matrix_df.index)))
    ax.set_yticklabels(matrix_df.index)
    ax.set_title(title)

    # annotate
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            v = data[i, j]
            if np.isnan(v):
                txt = "NA"
            else:
                if fmt == "int":
                    txt = str(int(round(v)))   # ✅ 不管 float/int 都轉整數顯示
                else:
                    txt = format(float(v), fmt)
            ax.text(j, i, txt, ha="center", va="center", fontsize=8)

    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(out_png, dpi=600)
    plt.close(fig)


def plot_overall_vs_topk(df_grid, out_png):
    # overall mean per model per topk, averaged over tumors
    piv = df_grid.pivot_table(index="TOPK", columns="Model", values="C_index_mean", aggfunc="mean").sort_index()
    fig, ax = plt.subplots(figsize=(10, 6))
    for m in piv.columns:
        ax.plot(piv.index.values, piv[m].values, marker="o", label=m)
    ax.set_xlabel("TOPK")
    ax.set_ylabel("Mean C-index (avg over tumors)")
    ax.set_title("Overall performance vs TOPK")
    ax.legend(fontsize=8, ncol=2)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_png, dpi=600)
    plt.close(fig)

def plot_best_model_per_tumor(df_grid, out_png):
    # for each tumor, find best row (max cindex) across model & topk
    best_rows = []
    for tumor, sub in df_grid.groupby("Tumor"):
        sub2 = sub.dropna(subset=["C_index_mean"]).copy()
        if len(sub2) == 0:
            continue
        r = sub2.loc[sub2["C_index_mean"].idxmax()]
        best_rows.append(r)
    if len(best_rows) == 0:
        return
    best = pd.DataFrame(best_rows)
    best = best.sort_values("C_index_mean", ascending=False)

    labels = [f'{t}\n{m}\nK={k}' for t,m,k in zip(best["Tumor"], best["Model"], best["TOPK"])]
    vals = best["C_index_mean"].values

    fig, ax = plt.subplots(figsize=(12, 6))
    ax.bar(np.arange(len(vals)), vals)
    ax.set_xticks(np.arange(len(vals)))
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("Best C-index")
    ax.set_title("Best (model, TOPK) per tumor")
    ax.set_ylim([max(0.45, float(np.nanmin(vals)-0.05)), min(0.95, float(np.nanmax(vals)+0.05))])
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_png, dpi=200)
    plt.close(fig)


# ============================================================
# MAIN
# ============================================================
def main():
    print("Loading sample sheet...")
    samples = pd.read_table(sample_sheet)[["File ID", "File Name", "Project ID"]].copy()
    samples = ensure_cols(samples)

    print("Loading clinical survival...")
    clinical = pd.read_csv(clinical_csv).copy()
    clinical["submitter_id"] = clinical["submitter_id"].astype(str).str.strip()

    case2surv, TIME_COL, EVENT_COL_USED = build_case2surv(clinical)
    print("\nDetected columns:")
    print("  TIME_COL =", TIME_COL)
    print("  EVENT_COL_USED =", EVENT_COL_USED)
    print("  usable survival cases =", len(case2surv))

    results = []

    # 你如果想把 p90 改成 p95 測試，改這裡：
    SLIDE_PERCENTILE = 90

    for tumor in TUMORS:
        tumor_samples = samples[samples["Project ID"] == tumor].copy()
        tumor_cases = tumor_samples["case_id"].unique().tolist()

        Ts, Es = [], []
        for cid in tumor_cases:
            if cid in case2surv:
                t, e = case2surv[cid]
                Ts.append(t); Es.append(e)
        n_pat = len(Es)
        n_evt = int(np.sum(np.array(Es) == 1)) if n_pat > 0 else 0

        print("\n" + "="*90)
        print(f"Tumor: {tumor} | survival patients={n_pat} | events={n_evt}")
        print("="*90)

        if n_pat < MIN_SURV_PATIENTS:
            print(f"❌ Skip {tumor}: too few survival patients (<{MIN_SURV_PATIENTS})")
            continue
        if n_evt < MIN_EVENTS:
            print(f"❌ Skip {tumor}: too few events (<{MIN_EVENTS})")
            continue

        for model_name in MODEL_DIRS.keys():
            model_dir = os.path.join(CACHED_TILES_ROOT, MODEL_DIRS[model_name])
            if not os.path.isdir(model_dir):
                print(f"  -> Model: {model_name}  ❌ missing dir: {model_dir}")
                continue

            print(f"\n  -> Build bags once: {tumor} | {model_name} | slide_pool=p{SLIDE_PERCENTILE}")
            bags, T, E, case_ids = build_patient_slide_bags(
                samples_df=tumor_samples[["pid", "case_id"]],
                case2surv=case2surv,
                model_name=model_name,
                percentile=SLIDE_PERCENTILE
            )

            if len(bags) < MIN_SURV_PATIENTS:
                print(f"     ❌ too few matched patients after join: {len(bags)}")
                continue
            if int(np.sum(E == 1)) < MIN_EVENTS:
                print(f"     ❌ too few events after join: {int(np.sum(E==1))}")
                continue

            # ✅ run multiple TOPK on same bags
            for topk in TOPK_LIST:
                print(f"     >>> Run TOPK={topk}")
                mean_ci, std_ci, fold_cis = run_cv_topk_fullbatch(bags, T, E, topk=topk)
                print(f"     => {tumor} | {model_name} | TOPK={topk} | C-index = {mean_ci:.4f} ± {std_ci:.4f}")

                results.append({
                    "Tumor": tumor,
                    "Model": model_name,
                    "TOPK": int(topk),
                    "Slide_pool_percentile": int(SLIDE_PERCENTILE),
                    "N_patients": int(len(bags)),
                    "N_events": int(np.sum(E == 1)),
                    "C_index_mean": float(mean_ci),
                    "C_index_std": float(std_ci),
                    "Fold_cindex": ";".join([f"{x:.4f}" for x in fold_cis]),
                })

                # incremental save
                pd.DataFrame(results).to_csv(OUTCSV_GRID, index=False)

    if len(results) == 0:
        print("\n❌ No results.")
        return

    df = pd.DataFrame(results)
    df.to_csv(OUTCSV_GRID, index=False)
    print("\n✅ Saved grid CSV:", OUTCSV_GRID)

    # ============================================================
    # BEST per (Tumor, Model): pick TOPK with max C-index
    # ============================================================
    best_rows = []
    for (tumor, model), sub in df.groupby(["Tumor", "Model"]):
        sub2 = sub.dropna(subset=["C_index_mean"]).copy()
        if len(sub2) == 0:
            continue
        r = sub2.loc[sub2["C_index_mean"].idxmax()]
        best_rows.append(r)
    df_best = pd.DataFrame(best_rows).reset_index(drop=True)
    df_best.to_csv(OUTCSV_BEST, index=False)
    print("✅ Saved best CSV:", OUTCSV_BEST)

    # ============================================================
    # PLOTS
    # ============================================================
    # (A) heatmap: best C-index per tumor-model (across TOPK)
    piv_best_ci = df_best.pivot_table(index="Tumor", columns="Model", values="C_index_mean", aggfunc="mean")
    outA = os.path.join(FIGDIR, "A_heatmap_best_cindex_across_topk.png")
    _save_heatmap(piv_best_ci, outA, "Best C-index per Tumor×Model (max over TOPK)", fmt=".3f")

    # (B) heatmap: best TOPK per tumor-model
    piv_best_k = df_best.pivot(index="Tumor", columns="Model", values="TOPK").astype(float)
    outB = os.path.join(FIGDIR, "B_heatmap_best_topk_across_topk.png")
    _save_heatmap(piv_best_k, outB, "Best TOPK per Tumor×Model (argmax over TOPK)", fmt="int")

    # (C) overall mean vs topk for each model (avg over tumors)
    outC = os.path.join(FIGDIR, "C_overall_mean_cindex_vs_topk.png")
    plot_overall_vs_topk(df, outC)

    # (D) best model per tumor (max over model & topk)
    outD = os.path.join(FIGDIR, "D_best_model_per_tumor.png")
    plot_best_model_per_tumor(df, outD)

    print("\n✅ All figures saved to:", FIGDIR)

    # print summary tables
    print("\n" + "="*90)
    print("SUMMARY: Best C-index per Tumor×Model (max over TOPK)")
    print("="*90)
    print(piv_best_ci.round(4).to_string())

    print("\n" + "="*90)
    print("SUMMARY: Best TOPK per Tumor×Model (argmax over TOPK)")
    print("="*90)
    print(piv_best_k.astype("Int64").to_string())


if __name__ == "__main__":
    main()


# In[2]:


import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# =========================
# PATHS
# =========================
OUTDIR = "./survival_fullbatch_results"
FIGDIR = os.path.join(OUTDIR, "figs")
os.makedirs(FIGDIR, exist_ok=True)

CSV_GRID = os.path.join(OUTDIR, "pan_cancer_topk_grid_fullbatch_cindex.csv")
assert os.path.exists(CSV_GRID), f"❌ 找不到 {CSV_GRID}，請確認你已經跑完 grid 訓練並輸出 CSV"

df = pd.read_csv(CSV_GRID)

# =========================
# BASIC CLEAN
# =========================
# 只用你關心的欄位
need_cols = ["Tumor", "Model", "TOPK", "C_index_mean"]
miss = [c for c in need_cols if c not in df.columns]
assert len(miss) == 0, f"❌ CSV 缺欄位: {miss}"

df = df[need_cols].copy()

# 保險：轉型
df["TOPK"] = df["TOPK"].astype(int)
df["C_index_mean"] = pd.to_numeric(df["C_index_mean"], errors="coerce")

# 移除 NA
df = df.dropna(subset=["C_index_mean"])

# 取你設定的 TOPK（如果 CSV 有多的，也不影響）
topk_list = sorted(df["TOPK"].unique().tolist())

# Model / Tumor 排序（依你希望順序，若不存在就自動忽略）
model_order_prefer = ["conch_v15","virchow2","ctranspath","midnight12k","phikon_v2","resnet50","uni_v2"]
model_order = [m for m in model_order_prefer if m in df["Model"].unique()]
# 若有其他 model 名稱，也加到最後
for m in sorted(df["Model"].unique()):
    if m not in model_order:
        model_order.append(m)

tumor_order = sorted(df["Tumor"].unique())

# =========================
# Helper: prepare box data
# =========================
def build_box_data(df_sub, model_order):
    """
    For one TOPK subset:
      return list_of_arrays (per model), labels
    each array length = #tumors (or less if missing)
    """
    data = []
    labels = []
    for m in model_order:
        vals = df_sub.loc[df_sub["Model"] == m, "C_index_mean"].values
        # vals should represent multiple tumors
        if len(vals) == 0:
            continue
        data.append(vals.astype(float))
        labels.append(m)
    return data, labels

# =========================
# Plot 1: boxplot grid (each panel = TOPK)
# =========================
n = len(topk_list)
ncols = int(np.ceil(np.sqrt(n)))
nrows = int(np.ceil(n / ncols))

fig, axes = plt.subplots(nrows=nrows, ncols=ncols, figsize=(5.2*ncols, 4.2*nrows), squeeze=False)

# 統一 y 軸範圍（用全資料的 min/max 加一點 margin）
ymin = float(df["C_index_mean"].min())
ymax = float(df["C_index_mean"].max())
pad = 0.03
ymin2 = max(0.45, ymin - pad)
ymax2 = min(0.95, ymax + pad)

for i, topk in enumerate(topk_list):
    r, c = divmod(i, ncols)
    ax = axes[r][c]

    sub = df[df["TOPK"] == topk].copy()

    box_data, labels = build_box_data(sub, model_order)

    ax.boxplot(
        box_data,
        labels=labels,
        showfliers=True
    )
    ax.set_title(f"TOPK = {topk}  (each box = model; points = tumors)")
    ax.set_ylabel("C-index (mean over CV folds)")
    ax.set_ylim([ymin2, ymax2])
    ax.grid(True, axis="y", alpha=0.3)
    ax.tick_params(axis="x", rotation=45)

# 把多餘子圖關掉
for j in range(n, nrows*ncols):
    r, c = divmod(j, ncols)
    axes[r][c].axis("off")

fig.tight_layout()
out_png1 = os.path.join(FIGDIR, "boxplot_grid_by_topk.png")
fig.savefig(out_png1, dpi=600)
plt.close(fig)

print("✅ Saved:", out_png1)

# =========================
# Plot 2: same grid but add jittered points per tumor (more readable)
# =========================
fig, axes = plt.subplots(nrows=nrows, ncols=ncols, figsize=(5.2*ncols, 4.2*nrows), squeeze=False)

rng = np.random.default_rng(42)

for i, topk in enumerate(topk_list):
    r, c = divmod(i, ncols)
    ax = axes[r][c]

    sub = df[df["TOPK"] == topk].copy()

    box_data, labels = build_box_data(sub, model_order)

    bp = ax.boxplot(
        box_data,
        labels=labels,
        showfliers=False   # 用自己的點來顯示離群
    )

    # 加上 tumor 點（jitter）
    for xi, m in enumerate(labels, start=1):
        vals = sub.loc[sub["Model"] == m, "C_index_mean"].values.astype(float)
        if len(vals) == 0:
            continue
        jitter = rng.normal(0, 0.06, size=len(vals))
        ax.scatter(np.full_like(vals, xi, dtype=float) + jitter, vals, s=18, alpha=0.8)

    ax.set_title(f"TOPK = {topk}")
    ax.set_ylabel("C-index (mean over CV folds)")
    ax.set_ylim([ymin2, ymax2])
    ax.grid(True, axis="y", alpha=0.3)
    ax.tick_params(axis="x", rotation=45)

for j in range(n, nrows*ncols):
    r, c = divmod(j, ncols)
    axes[r][c].axis("off")

fig.tight_layout()
out_png2 = os.path.join(FIGDIR, "boxplot_grid_by_topk_with_points.png")
fig.savefig(out_png2, dpi=600)
plt.close(fig)

print("✅ Saved:", out_png2)

# =========================
# Optional: also save summary table (mean±std across tumors) per TOPK×Model
# =========================
summary = df.pivot_table(index=["TOPK"], columns=["Model"], values="C_index_mean", aggfunc=["mean","std"])
summary_csv = os.path.join(OUTDIR, "summary_mean_std_across_tumors_by_topk_model.csv")
summary.to_csv(summary_csv)
print("✅ Saved:", summary_csv)


# In[3]:


#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os, re
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

# =========================
# CONFIG (keep consistent)
# =========================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
RANDOM_STATE = 42
N_FOLDS = 5

LR = 2e-4
WEIGHT_DECAY = 1e-4
EPOCHS = 300
PATIENCE = 30
CLIP_GRAD = 1.0
DROPOUT = 0.2

sample_sheet = "/home/holiday01/foundation/trident/gdc_sample_sheet_merged.tsv"
clinical_csv = "/home/holiday01/foundation/trident/TCGA_9cancer_clinical_survival.csv"

CACHED_TILES_ROOT = "/mnt/10t/cached_tiles_npy"
MODEL_DIRS = {
    "conch_v15": "conch_v15",
    "virchow2": "virchow2",
    "ctranspath": "ctranspath",
    "midnight12k": "midnight12k",
    "phikon_v2": "phikon_v2",
    "resnet50": "resnet50",
    "uni_v2": "uni_v2",
}

OUTDIR = "./survival_fullbatch_results"
OUTCSV_BEST = os.path.join(OUTDIR, "pan_cancer_topk_best_by_tumor_model.csv")
OOF_OUT = os.path.join(OUTDIR, "oof_risk_best_configs.tsv")
os.makedirs(OUTDIR, exist_ok=True)

# =========================
# helpers (same as yours)
# =========================
def pick_first_existing(candidates, cols):
    for c in candidates:
        if c in cols:
            return c
    return None

def ensure_cols(samples_df: pd.DataFrame):
    samples_df = samples_df.copy()
    samples_df["pid"] = samples_df["File Name"].astype(str).apply(lambda x: re.sub(r"\.svs$", "", x))
    samples_df["case_id"] = samples_df["pid"].astype(str).apply(lambda x: "-".join(x.split("-")[:3]))
    return samples_df

def _to_numeric_safe(s: pd.Series):
    return pd.to_numeric(s, errors="coerce")

def _to_event_binary_from_any(s: pd.Series):
    sn = pd.to_numeric(s, errors="coerce")
    if sn.notna().mean() > 0.8:
        v = sn.where(sn.isin([0, 1]), np.nan)
        if v.notna().sum() > 0:
            return v
    st = s.astype(str).str.strip().str.lower()

    def map_one(x):
        if "dead" in x or "deceas" in x or "died" in x:
            return 1
        if "alive" in x or "living" in x:
            return 0
        if x in ("1", "true", "yes"):
            return 1
        if x in ("0", "false", "no"):
            return 0
        return np.nan
    return st.map(map_one)

def build_case2surv(clinical_df: pd.DataFrame):
    df = clinical_df.copy()
    df["submitter_id"] = df["submitter_id"].astype(str).str.strip()

    TIME_COL = pick_first_existing(["OS_time", "os_time", "OS", "OS_MONTHS"], df.columns)
    if TIME_COL is None:
        raise ValueError("Cannot find OS_time column in clinical CSV.")
    df["_T"] = _to_numeric_safe(df[TIME_COL])

    cand_event = pick_first_existing(["OS_event_from_status", "OS_event", "os_event", "OS_event_derived"], df.columns)
    if cand_event is not None:
        df["_E"] = _to_event_binary_from_any(df[cand_event])
    else:
        status_col = pick_first_existing(["OS_status", "vital_status", "Vital_Status"], df.columns)
        if status_col is None:
            raise ValueError("Cannot find any event/status column for OS event.")
        df["_E"] = _to_event_binary_from_any(df[status_col])

    keep = df[df["_T"].notna() & df["_E"].notna()][["submitter_id", "_T", "_E"]].copy()
    case2surv = dict(zip(keep["submitter_id"], zip(keep["_T"].astype(float), keep["_E"].astype(float))))
    return case2surv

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

def slide_pool(tile_feats: np.ndarray, percentile=90):
    mu = tile_feats.mean(axis=0)
    pp = np.percentile(tile_feats, percentile, axis=0)
    mx = tile_feats.max(axis=0)
    return np.concatenate([mu, pp, mx], axis=0)

def build_patient_slide_bags(samples_df: pd.DataFrame, case2surv: dict, model_name: str, percentile=90):
    bags, Ts, Es, case_ids = [], [], [], []
    for case_id, g in samples_df.groupby("case_id"):
        if case_id not in case2surv:
            continue
        T, E = case2surv[case_id]
        if pd.isna(T) or pd.isna(E):
            continue
        slide_vecs = []
        for pid in g["pid"].tolist():
            tile = load_tile_npy(model_name, pid)
            if tile is None:
                continue
            slide_vecs.append(slide_pool(tile, percentile=percentile))
        if len(slide_vecs) == 0:
            continue
        bags.append(np.stack(slide_vecs, axis=0))   # (Si, F)
        Ts.append(float(T))
        Es.append(float(E))
        case_ids.append(case_id)
    return bags, np.array(Ts, dtype=float), np.array(Es, dtype=float), case_ids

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

def cox_ph_loss_fullbatch(risk, time, event):
    order = torch.argsort(time, descending=True)
    risk = risk[order]
    event = event[order]
    log_cum = torch.logcumsumexp(risk, dim=0)
    neg_ll = -(event * (risk - log_cum)).sum() / (event.sum() + 1e-9)
    return neg_ll

# =========================
# Model (same)
# =========================
class SlideTopKDeepSurv(nn.Module):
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
        slide_risk = self.slide_head(h).reshape(N, S)
        slide_risk = slide_risk.masked_fill(mask == 0, float("-inf"))
        k = min(self.topk, S)
        topk_vals, _ = torch.topk(slide_risk, k=k, dim=1)
        topk_vals = torch.where(torch.isfinite(topk_vals), topk_vals, torch.zeros_like(topk_vals))
        valid_counts = mask.sum(dim=1)
        k_eff = torch.clamp(valid_counts, min=1.0, max=float(self.topk))
        risk_patient = topk_vals.sum(dim=1) / k_eff
        return risk_patient

@torch.no_grad()
def predict_risk(model, X_t, M_t):
    model.eval()
    return model(X_t, M_t).detach().cpu().numpy()

def train_one_fold_return_oof_risk(Xtr, Mtr, Ttr, Etr, Xva, Mva, topk):
    Xtr_t = torch.tensor(Xtr, dtype=torch.float32, device=DEVICE)
    Mtr_t = torch.tensor(Mtr, dtype=torch.float32, device=DEVICE)
    Ttr_t = torch.tensor(Ttr, dtype=torch.float32, device=DEVICE)
    Etr_t = torch.tensor(Etr, dtype=torch.float32, device=DEVICE)

    Xva_t = torch.tensor(Xva, dtype=torch.float32, device=DEVICE)
    Mva_t = torch.tensor(Mva, dtype=torch.float32, device=DEVICE)

    model = SlideTopKDeepSurv(in_dim=Xtr.shape[2], dropout=DROPOUT, topk=topk).to(DEVICE)
    opt = optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)

    best_state = None
    best_ci_proxy = -1
    patience = 0

    # 用 training loss 最小 +（或你原本用 c-index 早停）
    # 這裡沿用你原本：每個 epoch 算一次 val risk，簡化用 partial likelihood proxy
    for epoch in range(1, EPOCHS + 1):
        model.train()
        opt.zero_grad()
        risk = model(Xtr_t, Mtr_t)
        risk = (risk - risk.mean()) / (risk.std() + 1e-6)
        loss = cox_ph_loss_fullbatch(risk, Ttr_t, Etr_t) + 1e-4 * (risk**2).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP_GRAD)
        opt.step()

        # 用 val 的 -loss 當 proxy（避免重寫 c-index）
        with torch.no_grad():
            rv = model(Xva_t, Mva_t)
            rv = (rv - rv.mean()) / (rv.std() + 1e-6)
            proxy = -float(cox_ph_loss_fullbatch(rv, torch.tensor(Tva_global, device=DEVICE)[0:len(rv)], torch.tensor(Eva_global, device=DEVICE)[0:len(rv)]))  # placeholder

        # 上面 proxy 那行不能直接用（Tva/Eva 在外面），所以我們下面會在主流程直接用 val c-index（更乾淨）
        # 這個 function 會在主流程被替換掉，因此留著骨架即可
        pass

    return None

def c_index(times, events, scores):
    n = 0
    n_correct = 0
    n_tied = 0
    for i in range(len(times)):
        for j in range(i + 1, len(times)):
            if times[i] == times[j]:
                continue
            if events[i] == 1 and times[i] < times[j]:
                n += 1
                if scores[i] > scores[j]:
                    n_correct += 1
                elif scores[i] == scores[j]:
                    n_tied += 1
            elif events[j] == 1 and times[j] < times[i]:
                n += 1
                if scores[j] > scores[i]:
                    n_correct += 1
                elif scores[i] == scores[j]:
                    n_tied += 1
    if n == 0:
        return 0.5
    return (n_correct + 0.5 * n_tied) / n

def run_cv_and_export_oof(bags, T, E, case_ids, topk):
    N = len(bags)
    y_strat = E.astype(int)
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)

    oof_risk = np.full(N, np.nan, dtype=float)
    oof_fold = np.full(N, -1, dtype=int)

    for fi, (tr_idx, va_idx) in enumerate(skf.split(np.zeros(N), y_strat), start=1):
        Xtr_flat = np.concatenate([bags[i] for i in tr_idx], axis=0)
        scaler = StandardScaler().fit(Xtr_flat)

        bags_tr = [scaler.transform(bags[i]) for i in tr_idx]
        bags_va = [scaler.transform(bags[i]) for i in va_idx]

        Xtr, Mtr = pad_slide_bags(bags_tr)
        Xva, Mva = pad_slide_bags(bags_va)

        Ttr, Etr = T[tr_idx], E[tr_idx]
        Tva, Eva = T[va_idx], E[va_idx]

        Xtr_t = torch.tensor(Xtr, dtype=torch.float32, device=DEVICE)
        Mtr_t = torch.tensor(Mtr, dtype=torch.float32, device=DEVICE)
        Ttr_t = torch.tensor(Ttr, dtype=torch.float32, device=DEVICE)
        Etr_t = torch.tensor(Etr, dtype=torch.float32, device=DEVICE)

        Xva_t = torch.tensor(Xva, dtype=torch.float32, device=DEVICE)
        Mva_t = torch.tensor(Mva, dtype=torch.float32, device=DEVICE)

        model = SlideTopKDeepSurv(in_dim=Xtr.shape[2], dropout=DROPOUT, topk=topk).to(DEVICE)
        opt = optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)

        best_ci = -1
        best_state = None
        patience = 0

        for epoch in range(1, EPOCHS + 1):
            model.train()
            opt.zero_grad()
            risk = model(Xtr_t, Mtr_t)
            risk = (risk - risk.mean()) / (risk.std() + 1e-6)
            loss = cox_ph_loss_fullbatch(risk, Ttr_t, Etr_t) + 1e-4 * (risk**2).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP_GRAD)
            opt.step()

            rv = predict_risk(model, Xva_t, Mva_t)
            ci = c_index(Tva, Eva, rv)

            if ci > best_ci:
                best_ci = ci
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                patience = 0
            else:
                patience += 1

            if patience >= PATIENCE:
                break

        if best_state is not None:
            model.load_state_dict(best_state)

        rv = predict_risk(model, Xva_t, Mva_t)
        oof_risk[va_idx] = rv
        oof_fold[va_idx] = fi

    out = pd.DataFrame({
        "case_id": case_ids,
        "time": T,
        "event": E,
        "risk_oof": oof_risk,
        "fold": oof_fold
    })
    return out

def main():
    print("Loading best configs:", OUTCSV_BEST)
    best = pd.read_csv(OUTCSV_BEST)
    if len(best) == 0:
        raise ValueError("OUTCSV_BEST is empty. Run training grid first.")

    print("Loading sample sheet...")
    samples = pd.read_table(sample_sheet)[["File ID", "File Name", "Project ID"]].copy()
    samples = ensure_cols(samples)

    print("Loading clinical survival...")
    clinical = pd.read_csv(clinical_csv).copy()
    clinical["submitter_id"] = clinical["submitter_id"].astype(str).str.strip()
    case2surv = build_case2surv(clinical)

    all_rows = []
    for _, r in best.iterrows():
        tumor = r["Tumor"]
        model = r["Model"]
        topk = int(r["TOPK"])

        tumor_samples = samples[samples["Project ID"] == tumor].copy()
        bags, T, E, case_ids = build_patient_slide_bags(
            samples_df=tumor_samples[["pid","case_id"]],
            case2surv=case2surv,
            model_name=model,
            percentile=int(r.get("Slide_pool_percentile", 90))
        )

        if len(bags) == 0:
            continue

        print(f"\n[OOF] {tumor} | {model} | best TOPK={topk} | N={len(bags)} events={int(np.sum(E==1))}")
        oof = run_cv_and_export_oof(bags, T, E, case_ids, topk=topk)
        oof["Tumor"] = tumor
        oof["Model"] = model
        oof["TOPK"] = topk
        all_rows.append(oof)

    out = pd.concat(all_rows, axis=0, ignore_index=True)
    out.to_csv(OOF_OUT, sep="\t", index=False)
    print("\n✅ Saved:", OOF_OUT)

if __name__ == "__main__":
    main()


# In[9]:


#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os, re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# =========================
# INPUTS
# =========================
OUTDIR = "./survival_fullbatch_results"
FIGDIR = os.path.join(OUTDIR, "figs_pan_cancer")
os.makedirs(FIGDIR, exist_ok=True)

OUTCSV_GRID = os.path.join(OUTDIR, "pan_cancer_topk_grid_fullbatch_cindex.csv")
OUTCSV_BEST = os.path.join(OUTDIR, "pan_cancer_topk_best_by_tumor_model.csv")
OOF_TSV     = os.path.join(OUTDIR, "oof_risk_best_configs.tsv")

# clinical for covariates in multivariable Cox
clinical_csv = "/home/holiday01/foundation/trident/TCGA_9cancer_clinical_survival.csv"

# pick 2-3 representative cancers for KM/forest
REP_TUMORS = ["TCGA-COAD", "TCGA-LUAD", "TCGA-PAAD"]  # 你可改

# baseline choice for KM comparison:
# - "Baseline" here = resnet50 (best topk) within that tumor (if exists)
BASELINE_MODEL = "resnet50"

# =========================
# Plotting helpers
# =========================
def save_heatmap(matrix_df, out_png, title, fmt=".3f"):
    data = matrix_df.values.astype(float)
    fig, ax = plt.subplots(figsize=(1.2*len(matrix_df.columns)+4, 0.6*len(matrix_df.index)+3))
    im = ax.imshow(data, aspect="auto")
    ax.set_xticks(np.arange(len(matrix_df.columns)))
    ax.set_xticklabels(matrix_df.columns, rotation=45, ha="right")
    ax.set_yticks(np.arange(len(matrix_df.index)))
    ax.set_yticklabels(matrix_df.index)
    ax.set_title(title)
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            v = data[i, j]
            txt = "NA" if np.isnan(v) else format(float(v), fmt)
            ax.text(j, i, txt, ha="center", va="center", fontsize=8)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(out_png, dpi=600)
    plt.close(fig)

def radar_chart(model_names, scores_dict, out_png, title):
    """
    scores_dict: {model: [avg_perf, stability, smallN_perf]}
    """
    labels = ["Mean performance", "Stability", "Small-sample"]
    n = len(labels)
    angles = np.linspace(0, 2*np.pi, n, endpoint=False).tolist()
    angles += angles[:1]

    fig = plt.figure(figsize=(8, 7))
    ax = plt.subplot(111, polar=True)
    ax.set_title(title, y=1.08)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(labels)

    ax.set_ylim(0, 1)

    for m in model_names:
        vals = scores_dict[m]
        vals = vals + vals[:1]
        ax.plot(angles, vals, linewidth=2, label=m)
        ax.fill(angles, vals, alpha=0.08)

    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.2), ncol=2, fontsize=8)
    fig.tight_layout()
    fig.savefig(out_png, dpi=600)
    plt.close(fig)

def km_step(times, events):
    """
    simple Kaplan–Meier estimator (no lifelines dependency)
    returns: t_unique, S(t)
    """
    df = pd.DataFrame({"t": times, "e": events}).sort_values("t")
    t_unique = np.sort(df["t"].unique())
    n_at_risk = len(df)
    S = 1.0
    xs = [0.0]
    ys = [1.0]

    for t in t_unique:
        d = int(df[(df["t"] == t) & (df["e"] == 1)].shape[0])
        c = int(df[(df["t"] == t) & (df["e"] == 0)].shape[0])
        if n_at_risk > 0 and d > 0:
            S *= (1.0 - d / n_at_risk)
            xs += [t, t]
            ys += [ys[-1], S]
        n_at_risk -= (d + c)

    return np.array(xs), np.array(ys)

def plot_km_two_groups(df, out_png, title):
    """
    df columns: time, event, group (0/1)
    """
    fig, ax = plt.subplots(figsize=(6.5, 5))
    for g, name in [(0, "Low risk"), (1, "High risk")]:
        sub = df[df["group"] == g]
        x, y = km_step(sub["time"].values, sub["event"].values)
        ax.step(x, y, where="post", label=f"{name} (n={len(sub)})")
    ax.set_xlabel("Time")
    ax.set_ylabel("Survival probability")
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_png, dpi=600)
    plt.close(fig)

def forest_plot(hr_df, out_png, title):
    """
    hr_df columns: var, HR, lo, hi, p
    """
    fig, ax = plt.subplots(figsize=(7.5, max(3.5, 0.45*len(hr_df)+1)))
    y = np.arange(len(hr_df))[::-1]
    ax.hlines(y, hr_df["lo"], hr_df["hi"])
    ax.plot(hr_df["HR"], y, "o")
    ax.vlines(1.0, -1, len(hr_df)+1, linestyles="dashed")

    ax.set_yticks(y)
    ax.set_yticklabels([f"{v} (p={p:.3g})" for v, p in zip(hr_df["var"], hr_df["p"])])
    ax.set_xlabel("Hazard Ratio (log scale)")
    ax.set_xscale("log")
    ax.set_title(title)
    ax.grid(True, axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_png, dpi=600)
    plt.close(fig)

def try_multivariable_cox(df, covariates):
    """
    Robust multivariable Cox with:
      - drop NaN/inf
      - drop constant / near-constant cols
      - z-score continuous cols (risk_oof, age)
      - penalizer to help convergence
    Fallback:
      - if multivariable fails, fit univariable Cox on risk_oof only.
    returns hr table for plotting, or None
    """
    try:
        from lifelines import CoxPHFitter
    except Exception:
        return None

    use_cols = ["time", "event", "risk_oof"] + list(covariates)
    d = df[use_cols].copy()

    # ---- basic cleaning ----
    for c in use_cols:
        d[c] = pd.to_numeric(d[c], errors="coerce") if c not in covariates else d[c]

    # keep finite only for numeric cols
    for c in ["time", "event", "risk_oof"]:
        d.loc[~np.isfinite(pd.to_numeric(d[c], errors="coerce")), c] = np.nan

    # drop missing
    d = d.dropna(subset=["time", "event", "risk_oof"]).copy()

    # event must be 0/1
    d["event"] = pd.to_numeric(d["event"], errors="coerce")
    d = d[d["event"].isin([0, 1])].copy()

    # add covariates, drop rows if covariates missing (multivariable requires complete cases)
    covs = []
    for c in covariates:
        if c not in d.columns:
            continue
        # convert to numeric if it should be numeric
        if c in ("age", "stage_num", "sex_male"):
            d[c] = pd.to_numeric(d[c], errors="coerce")
        covs.append(c)

    if len(d) < 50:
        return None
    if d["event"].sum() < 10:
        return None

    # ---- drop constant / near-constant covariates ----
    keep_covs = []
    for c in covs:
        s = d[c]
        s_nonan = s.dropna()
        if len(s_nonan) < 30:
            continue
        if s_nonan.nunique() <= 1:
            continue
        # near-constant numeric (var too small)
        if pd.api.types.is_numeric_dtype(s_nonan) and float(s_nonan.var()) < 1e-8:
            continue
        keep_covs.append(c)

    covs = keep_covs

    # complete-case for multivariable
    d_multi = d[["time", "event", "risk_oof"] + covs].dropna().copy()
    if len(d_multi) < 50 or d_multi["event"].sum() < 10:
        covs = []
        d_multi = d[["time", "event", "risk_oof"]].dropna().copy()

    # ---- z-score continuous vars ----
    def zscore(col):
        x = d_multi[col].astype(float).values
        mu = np.nanmean(x)
        sd = np.nanstd(x)
        if sd < 1e-9:
            return d_multi[col] * 0.0
        return (d_multi[col] - mu) / sd

    d_multi["risk_oof"] = pd.to_numeric(d_multi["risk_oof"], errors="coerce")
    d_multi["risk_oof"] = zscore("risk_oof")

    if "age" in d_multi.columns:
        d_multi["age"] = pd.to_numeric(d_multi["age"], errors="coerce")
        d_multi["age"] = zscore("age")

    # ---- fit multivariable Cox (with penalizer) ----
    def fit_and_extract(dd, penalizer=0.1):
        cph = CoxPHFitter(penalizer=penalizer)  # ✅ 這個是關鍵：避免發散
        cph.fit(dd, duration_col="time", event_col="event")
        s = cph.summary.reset_index().rename(columns={"index": "var"})
        out = pd.DataFrame({
            "var": s["var"],
            "HR": s["exp(coef)"].astype(float),
            "lo": s["exp(coef) lower 95%"].astype(float),
            "hi": s["exp(coef) upper 95%"].astype(float),
            "p": s["p"].astype(float),
        })
        return out

    try:
        hr = fit_and_extract(d_multi, penalizer=0.1)
        return hr
    except Exception as e1:
        # try stronger penalizer
        try:
            hr = fit_and_extract(d_multi, penalizer=1.0)
            return hr
        except Exception as e2:
            # ---- fallback: univariable Cox on risk only ----
            try:
                d_uni = d[["time", "event", "risk_oof"]].dropna().copy()
                d_uni["risk_oof"] = pd.to_numeric(d_uni["risk_oof"], errors="coerce")
                d_uni = d_uni.replace([np.inf, -np.inf], np.nan).dropna()
                if len(d_uni) < 50 or d_uni["event"].sum() < 10:
                    return None
                d_uni["risk_oof"] = (d_uni["risk_oof"] - d_uni["risk_oof"].mean()) / (d_uni["risk_oof"].std() + 1e-9)

                hr = fit_and_extract(d_uni, penalizer=0.1)
                return hr
            except Exception:
                return None

# =========================
# MAIN
# =========================
def main():
    df_grid = pd.read_csv(OUTCSV_GRID)
    df_best = pd.read_csv(OUTCSV_BEST)

    # -------------------------
    # (A) Heatmap: best C-index (Tumor×Model)
    # -------------------------
    piv = df_best.pivot_table(index="Tumor", columns="Model", values="C_index_mean", aggfunc="mean")
    outA = os.path.join(FIGDIR, "FIG_PAN_A_heatmap_best_cindex.png")
    save_heatmap(piv, outA, "Pan-cancer Survival Performance (Best TOPK): C-index Heatmap", fmt=".3f")

    # -------------------------
    # (B) Radar chart: mean perf / stability / small-sample perf
    # definition:
    #   mean perf      = avg C-index across tumors (best TOPK)
    #   stability      = 1 - std(C-index across tumors) (normalized)
    #   small-sample   = avg C-index on bottom-quantile N_patients tumors
    # -------------------------
    models = sorted(df_best["Model"].unique().tolist())
    # mean perf
    mean_perf = df_best.groupby("Model")["C_index_mean"].mean()

    # stability (smaller std is better)
    std_perf = df_best.groupby("Model")["C_index_mean"].std().fillna(0.0)
    stab_raw = 1.0 - std_perf  # later normalize

    # small-sample: define small tumors as lowest 30% by N_patients (within df_best rows)
    q = df_best["N_patients"].quantile(0.3)
    small = df_best[df_best["N_patients"] <= q]
    small_perf = small.groupby("Model")["C_index_mean"].mean()

    # normalize to 0-1
    def norm01(s):
        s = s.reindex(models).fillna(s.mean() if np.isfinite(s.mean()) else 0.0)
        mn, mx = float(s.min()), float(s.max())
        if mx - mn < 1e-9:
            return pd.Series(np.ones(len(s))*0.5, index=s.index)
        return (s - mn) / (mx - mn)

    mean_n = norm01(mean_perf)
    stab_n = norm01(stab_raw)
    small_n = norm01(small_perf)

    scores = {m: [float(mean_n[m]), float(stab_n[m]), float(small_n[m])] for m in models}
    outB = os.path.join(FIGDIR, "FIG_PAN_B_radar_model_scores.png")
    radar_chart(models, scores, outB, "Model Summary (Best TOPK): Mean / Stability / Small-sample")

    # -------------------------
    # (C–E) KM Curves: top model vs baseline for 2–3 tumors
    # Need OOF risk
    # -------------------------
    oof = pd.read_table(OOF_TSV)
    # pick top1 model per tumor from df_best (max cindex over models)
    top1 = df_best.sort_values("C_index_mean", ascending=False).groupby("Tumor").head(1)
    top1_map = dict(zip(top1["Tumor"], top1["Model"]))

    # baseline availability per tumor
    baseline_exists = set(df_best[df_best["Model"] == BASELINE_MODEL]["Tumor"].unique().tolist())

    # -------------------------
    # clinical covariates for Cox
    # -------------------------
    clinical = pd.read_csv(clinical_csv).copy()
    clinical["submitter_id"] = clinical["submitter_id"].astype(str).str.strip()
    # best-effort covariate detection
    AGE_COL = None
    for c in ["age_at_diagnosis", "Age", "age", "AGE"]:
        if c in clinical.columns:
            AGE_COL = c; break

    STAGE_COL = None
    for c in ["ajcc_pathologic_stage", "AJCC_PATHOLOGIC_STAGE", "pathologic_stage", "stage"]:
        if c in clinical.columns:
            STAGE_COL = c; break

    SEX_COL = None
    for c in ["gender", "sex", "Gender", "Sex"]:
        if c in clinical.columns:
            SEX_COL = c; break

    clin_idx = clinical.set_index("submitter_id", drop=False)

    def stage_to_num(x):
        if pd.isna(x): return np.nan
        s = str(x).upper()
        if "IV" in s: return 4
        if "III" in s: return 3
        if "II" in s: return 2
        if "I" in s: return 1
        return np.nan

    for tumor in REP_TUMORS:
        if tumor not in top1_map:
            continue

        m_top = top1_map[tumor]
        # if baseline not available, skip baseline curve but still do top
        has_base = tumor in baseline_exists

        # -------- KM: TOP model --------
        df_top = oof[(oof["Tumor"] == tumor) & (oof["Model"] == m_top)].copy()
        if len(df_top) >= 30 and df_top["risk_oof"].notna().sum() > 0:
            med = df_top["risk_oof"].median()
            df_top["group"] = (df_top["risk_oof"] >= med).astype(int)
            outC = os.path.join(FIGDIR, f"FIG_PAN_KM_{tumor}_TOP_{m_top}.png")
            plot_km_two_groups(df_top.rename(columns={"time":"time","event":"event"}), outC,
                              f"{tumor}: KM curve (Top model={m_top}, split by median risk)")
        # -------- KM: BASELINE --------
        if has_base:
            df_b = oof[(oof["Tumor"] == tumor) & (oof["Model"] == BASELINE_MODEL)].copy()
            if len(df_b) >= 30 and df_b["risk_oof"].notna().sum() > 0:
                med = df_b["risk_oof"].median()
                df_b["group"] = (df_b["risk_oof"] >= med).astype(int)
                outD = os.path.join(FIGDIR, f"FIG_PAN_KM_{tumor}_BASE_{BASELINE_MODEL}.png")
                plot_km_two_groups(df_b.rename(columns={"time":"time","event":"event"}), outD,
                                  f"{tumor}: KM curve (Baseline={BASELINE_MODEL}, split by median risk)")

        # -------- (F) Forest HR: multivariable Cox (top model) --------
        # build covariates table
        df_hr = df_top.copy()
        if len(df_hr) >= 30:
            # merge covariates from clinical
            df_hr["submitter_id"] = df_hr["case_id"]
            if AGE_COL is not None:
                df_hr["age"] = pd.to_numeric(df_hr["submitter_id"].map(lambda cid: clin_idx.loc[cid, AGE_COL] if cid in clin_idx.index else np.nan), errors="coerce")
                # some TCGA age is days; auto-convert if too large
                if df_hr["age"].median(skipna=True) > 150:
                    df_hr["age"] = df_hr["age"] / 365.25
            if STAGE_COL is not None:
                df_hr["stage_num"] = df_hr["submitter_id"].map(lambda cid: stage_to_num(clin_idx.loc[cid, STAGE_COL]) if cid in clin_idx.index else np.nan)
            if SEX_COL is not None:
                sx = df_hr["submitter_id"].map(lambda cid: clin_idx.loc[cid, SEX_COL] if cid in clin_idx.index else np.nan)
                sx = sx.astype(str).str.lower().map(lambda x: 1 if "male" in x or x == "m" else (0 if "female" in x or x == "f" else np.nan))
                df_hr["sex_male"] = pd.to_numeric(sx, errors="coerce")

            covs = []
            if "age" in df_hr.columns: covs.append("age")
            if "stage_num" in df_hr.columns: covs.append("stage_num")
            if "sex_male" in df_hr.columns: covs.append("sex_male")

            hr_table = try_multivariable_cox(df_hr.rename(columns={"time":"time","event":"event"}), covariates=covs)
            if hr_table is not None:
                # keep only risk + covariates, order risk first
                hr_table["order"] = hr_table["var"].map(lambda v: 0 if v == "risk_oof" else 1)
                hr_table = hr_table.sort_values(["order","p"], ascending=[True, True]).drop(columns=["order"])
                outF = os.path.join(FIGDIR, f"FIG_PAN_F_forest_hr_{tumor}_{m_top}.png")
                forest_plot(hr_table, outF, f"{tumor}: Multivariable Cox (Top model={m_top})")
            else:
                print(f"[WARN] lifelines not available or insufficient data -> skip forest for {tumor}")

    # -------------------------
    # SUPP: boxplot grid, each grid = a TOPK
    # -------------------------
    # objective: compare models across tumors for each topk
    topks = sorted(df_grid["TOPK"].unique().tolist())
    models_all = sorted(df_grid["Model"].unique().tolist())

    ncols = 3
    nrows = int(np.ceil(len(topks) / ncols))
    fig, axes = plt.subplots(nrows=nrows, ncols=ncols, figsize=(5*ncols, 4*nrows))
    axes = np.array(axes).reshape(-1)

    for i, k in enumerate(topks):
        ax = axes[i]
        sub = df_grid[df_grid["TOPK"] == k].copy()
        data = []
        labels = []
        for m in models_all:
            v = sub[sub["Model"] == m]["C_index_mean"].dropna().values
            if len(v) == 0:
                continue
            data.append(v)
            labels.append(m)
        if len(data) > 0:
            ax.boxplot(data, labels=labels, showfliers=False)
            ax.set_title(f"TOPK={k}")
            ax.set_ylabel("C-index")
            ax.tick_params(axis="x", rotation=45)
            ax.grid(True, axis="y", alpha=0.3)
        else:
            ax.set_axis_off()

    for j in range(i+1, len(axes)):
        axes[j].set_axis_off()

    fig.suptitle("Supplementary: Model performance distribution across tumors (each panel = TOPK)", y=1.02)
    fig.tight_layout()
    outS = os.path.join(FIGDIR, "SUPP_boxplot_grid_by_topk.png")
    fig.savefig(outS, dpi=600, bbox_inches="tight")
    plt.close(fig)

    print("\n✅ Done. Figures saved to:", FIGDIR)
    print("  - A Heatmap:", outA)
    print("  - B Radar  :", outB)
    print("  - SUPP boxplot grid:", outS)

if __name__ == "__main__":
    main()


# In[6]:


#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# =========================
# CONFIG
# =========================
OUTDIR = "./survival_fullbatch_results"
FIGDIR = os.path.join(OUTDIR, "figs_bubble")
os.makedirs(FIGDIR, exist_ok=True)

OUTCSV_GRID = os.path.join(OUTDIR, "pan_cancer_topk_grid_fullbatch_cindex.csv")
OUTCSV_BEST = os.path.join(OUTDIR, "pan_cancer_topk_best_by_tumor_model.csv")

# 視覺化顯示範圍（可以依你結果微調）
VMIN, VMAX = 0.50, 0.85

# 圓點大小範圍（pt^2）
SIZE_MIN, SIZE_MAX = 60, 1600

# 文字顯示（格內顯示數字會更像 paper）
SHOW_TEXT = True
TEXT_FMT = "{:.3f}"


# =========================
# Helpers
# =========================
def _scale_sizes(values, vmin, vmax, smin, smax):
    """Map values to bubble sizes."""
    v = np.array(values, dtype=float)
    v = np.clip(v, vmin, vmax)
    t = (v - vmin) / (vmax - vmin + 1e-9)  # 0..1
    return smin + t * (smax - smin)

def _prep_matrix(df, index_col="Tumor", col_col="Model", val_col="C_index_mean"):
    """Return pivot matrix with ordered index/cols."""
    piv = df.pivot_table(index=index_col, columns=col_col, values=val_col, aggfunc="mean")
    piv = piv.sort_index(axis=0)
    piv = piv.sort_index(axis=1)
    return piv

def bubble_matrix(piv, out_png, title, vmin=0.5, vmax=0.85,
                  size_min=60, size_max=1600, show_text=True):
    """
    piv: DataFrame index=tumor, columns=model, values=c-index
    """
    tumors = list(piv.index)
    models = list(piv.columns)
    data = piv.values.astype(float)

    # coordinates
    xs, ys, vals = [], [], []
    for i in range(len(tumors)):
        for j in range(len(models)):
            v = data[i, j]
            if np.isnan(v):
                continue
            xs.append(j)
            ys.append(i)
            vals.append(v)

    sizes = _scale_sizes(vals, vmin, vmax, size_min, size_max)

    fig_w = max(10, 1.15 * len(models) + 4)
    fig_h = max(6, 0.65 * len(tumors) + 3)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))

    sc = ax.scatter(xs, ys, s=sizes, c=vals, cmap="viridis",
                    vmin=vmin, vmax=vmax, alpha=0.9, edgecolors="black", linewidths=0.4)

    # ticks/labels
    ax.set_xticks(np.arange(len(models)))
    ax.set_xticklabels(models, rotation=45, ha="right")
    ax.set_yticks(np.arange(len(tumors)))
    ax.set_yticklabels(tumors)

    # grid lines (matrix look)
    ax.set_xlim(-0.5, len(models) - 0.5)
    ax.set_ylim(len(tumors) - 0.5, -0.5)
    ax.set_xticks(np.arange(-.5, len(models), 1), minor=True)
    ax.set_yticks(np.arange(-.5, len(tumors), 1), minor=True)
    ax.grid(which="minor", linestyle="-", linewidth=0.6, alpha=0.25)
    ax.tick_params(which="minor", bottom=False, left=False)

    ax.set_title(title)

    # annotate numbers
    if show_text:
        for x, y, v in zip(xs, ys, vals):
            ax.text(x, y, TEXT_FMT.format(v), ha="center", va="center", fontsize=8)

    cbar = fig.colorbar(sc, ax=ax, fraction=0.030, pad=0.02)
    cbar.set_label("C-index")

    fig.tight_layout()
    fig.savefig(out_png, dpi=600, bbox_inches="tight")
    plt.close(fig)

def bubble_panels_by_topk(df_grid, out_png, vmin=0.5, vmax=0.85,
                          size_min=40, size_max=900, show_text=False):
    """
    df_grid contains columns: Tumor, Model, TOPK, C_index_mean
    Produce multi-panel (facet) bubble matrices, each panel = one TOPK.
    """
    topks = sorted(df_grid["TOPK"].dropna().unique().astype(int).tolist())
    if len(topks) == 0:
        return

    # layout
    n = len(topks)
    ncols = min(3, n)
    nrows = int(math.ceil(n / ncols))

    # consistent axis ordering across panels
    tumors = sorted(df_grid["Tumor"].unique().tolist())
    models = sorted(df_grid["Model"].unique().tolist())

    fig_w = max(12, 5.2 * ncols)
    fig_h = max(6, 3.8 * nrows)
    fig, axes = plt.subplots(nrows=nrows, ncols=ncols, figsize=(fig_w, fig_h))
    if nrows == 1 and ncols == 1:
        axes = np.array([[axes]])
    elif nrows == 1:
        axes = np.array([axes])
    elif ncols == 1:
        axes = np.array([[ax] for ax in axes])

    # global colorbar needs one mappable; create later
    mappable = None

    for idx, k in enumerate(topks):
        r = idx // ncols
        c = idx % ncols
        ax = axes[r, c]

        sub = df_grid[df_grid["TOPK"] == k].copy()
        piv = sub.pivot_table(index="Tumor", columns="Model", values="C_index_mean", aggfunc="mean")
        piv = piv.reindex(index=tumors, columns=models)

        data = piv.values.astype(float)
        xs, ys, vals = [], [], []
        for i in range(len(tumors)):
            for j in range(len(models)):
                v = data[i, j]
                if np.isnan(v):
                    continue
                xs.append(j); ys.append(i); vals.append(v)

        sizes = _scale_sizes(vals, vmin, vmax, size_min, size_max)

        sc = ax.scatter(xs, ys, s=sizes, c=vals, cmap="viridis",
                        vmin=vmin, vmax=vmax, alpha=0.9, edgecolors="black", linewidths=0.35)
        if mappable is None:
            mappable = sc

        ax.set_title(f"TOPK = {k}")

        ax.set_xticks(np.arange(len(models)))
        ax.set_xticklabels(models, rotation=45, ha="right", fontsize=8)
        ax.set_yticks(np.arange(len(tumors)))
        ax.set_yticklabels(tumors, fontsize=8)

        ax.set_xlim(-0.5, len(models) - 0.5)
        ax.set_ylim(len(tumors) - 0.5, -0.5)
        ax.set_xticks(np.arange(-.5, len(models), 1), minor=True)
        ax.set_yticks(np.arange(-.5, len(tumors), 1), minor=True)
        ax.grid(which="minor", linestyle="-", linewidth=0.5, alpha=0.20)
        ax.tick_params(which="minor", bottom=False, left=False)

        if show_text:
            for x, y, v in zip(xs, ys, vals):
                ax.text(x, y, f"{v:.3f}", ha="center", va="center", fontsize=6)

    # turn off unused axes
    for idx2 in range(n, nrows * ncols):
        r = idx2 // ncols
        c = idx2 % ncols
        axes[r, c].axis("off")

    # shared colorbar
    if mappable is not None:
        cbar = fig.colorbar(mappable, ax=axes.ravel().tolist(), fraction=0.020, pad=0.02)
        cbar.set_label("C-index")

    fig.suptitle("Bubble Matrix by TOPK (each panel = one TOPK)", y=1.02, fontsize=14)
    fig.tight_layout()
    fig.savefig(out_png, dpi=600, bbox_inches="tight")
    plt.close(fig)


# =========================
# MAIN
# =========================
def main():
    # -------------------------
    # (D1) Best-over-topk matrix
    # -------------------------
    if not os.path.exists(OUTCSV_BEST):
        raise FileNotFoundError(f"Missing: {OUTCSV_BEST}")

    df_best = pd.read_csv(OUTCSV_BEST)
    piv_best = _prep_matrix(df_best, "Tumor", "Model", "C_index_mean")

    out1 = os.path.join(FIGDIR, "D1_bubble_matrix_best_over_topk.png")
    bubble_matrix(
        piv_best,
        out1,
        title="Pan-cancer Survival Performance (Bubble Matrix, Best over TOPK)",
        vmin=VMIN, vmax=VMAX,
        size_min=SIZE_MIN, size_max=SIZE_MAX,
        show_text=SHOW_TEXT
    )
    print("✅ Saved:", out1)

    # -------------------------
    # (D2) Facet panels by TOPK (if grid exists)
    # -------------------------
    if os.path.exists(OUTCSV_GRID):
        df_grid = pd.read_csv(OUTCSV_GRID)
        need_cols = {"Tumor", "Model", "TOPK", "C_index_mean"}
        if need_cols.issubset(df_grid.columns):
            out2 = os.path.join(FIGDIR, "D2_bubble_panels_each_topk.png")
            bubble_panels_by_topk(
                df_grid,
                out2,
                vmin=VMIN, vmax=VMAX,
                size_min=40, size_max=900,
                show_text=False   # facets 建議不顯示字，太擠
            )
            print("✅ Saved:", out2)
        else:
            print("⚠️ Grid CSV missing required columns, skip D2 panels.")
    else:
        print("⚠️ Grid CSV not found, skip D2 panels.")

    print("✅ All bubble figures saved to:", FIGDIR)

if __name__ == "__main__":
    main()


# In[8]:


#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# =========================
# CONFIG
# =========================
GRID_CSV = "./survival_fullbatch_results/pan_cancer_topk_grid_fullbatch_cindex.csv"
OUTDIR = "./survival_fullbatch_results/figs/radar"
os.makedirs(OUTDIR, exist_ok=True)

# 固定癌種順序（照你常用那 9 癌）
TUMOR_ORDER = [
    "TCGA-BRCA","TCGA-COAD","TCGA-STAD","TCGA-LGG","TCGA-HNSC",
    "TCGA-SKCM","TCGA-CESC","TCGA-LUAD","TCGA-PAAD"
]

# 兩種模式二選一：
MODE = "best_over_topk"   # "fixed_topk" 或 "best_over_topk"
FIXED_TOPK = 50           # MODE="fixed_topk" 時會用到

# 圖的 y 軸範圍（C-index 常見 0.5~0.85）
R_MIN = 0.5
R_MAX = 0.85

# 字體大小
TITLE_FONTSIZE = 14


# =========================
# HELPER: Radar Plot
# =========================
def radar_plot(categories, values, title, out_png):
    """
    categories: list[str] length N
    values: list[float] length N
    """
    N = len(categories)
    angles = np.linspace(0, 2*np.pi, N, endpoint=False).tolist()

    # close the loop
    values_closed = values + values[:1]
    angles_closed = angles + angles[:1]

    fig = plt.figure(figsize=(8, 8))
    ax = plt.subplot(111, polar=True)

    # labels
    ax.set_xticks(angles)
    ax.set_xticklabels([c.replace("TCGA-","") for c in categories], fontsize=12)

    # radius limits
    ax.set_ylim(R_MIN, R_MAX)

    # radial grid ticks
    # 你可依喜好調整刻度密度
    rticks = np.round(np.linspace(R_MIN, R_MAX, 8), 2)
    ax.set_yticks(rticks)
    ax.set_yticklabels([f"{t:.1f}" for t in rticks], fontsize=11)

    # line + fill
    ax.plot(angles_closed, values_closed, linewidth=2)
    ax.fill(angles_closed, values_closed, alpha=0.25)

    ax.set_title(title, y=1.08, fontsize=TITLE_FONTSIZE)
    fig.tight_layout()
    fig.savefig(out_png, dpi=600)
    plt.close(fig)


def pick_best_topk_per_tumor_for_model(subdf):
    """
    subdf: rows for one model, containing Tumor, TOPK, C_index_mean
    For each tumor: pick max C-index; tie -> smaller TOPK
    Return a df with one row per tumor.
    """
    out = []
    for tumor, g in subdf.groupby("Tumor"):
        g = g.dropna(subset=["C_index_mean", "TOPK"]).copy()
        if len(g) == 0:
            continue
        g = g.sort_values(["C_index_mean", "TOPK"], ascending=[False, True])
        out.append(g.iloc[0])
    if len(out) == 0:
        return pd.DataFrame()
    return pd.DataFrame(out)


# =========================
# MAIN
# =========================
def main():
    if not os.path.exists(GRID_CSV):
        raise FileNotFoundError(f"Cannot find: {GRID_CSV}")

    df = pd.read_csv(GRID_CSV)

    need = ["Tumor", "Model", "TOPK", "C_index_mean"]
    miss = [c for c in need if c not in df.columns]
    if miss:
        raise ValueError(f"Missing columns in grid csv: {miss}")

    df = df.copy()
    df["C_index_mean"] = pd.to_numeric(df["C_index_mean"], errors="coerce")
    df["TOPK"] = pd.to_numeric(df["TOPK"], errors="coerce")
    df = df.dropna(subset=["Tumor", "Model", "TOPK", "C_index_mean"]).copy()

    models = sorted(df["Model"].unique().tolist())

    # 固定腫瘤順序，只保留存在的
    tumors = [t for t in TUMOR_ORDER if t in set(df["Tumor"])]

    print("Models:", models)
    print("Tumors:", tumors)
    print("MODE:", MODE)

    for model in models:
        sub = df[df["Model"] == model].copy()
        if len(sub) == 0:
            continue

        if MODE == "fixed_topk":
            sub = sub[sub["TOPK"] == FIXED_TOPK].copy()
            title = f"{model} Performance (TOPK={FIXED_TOPK})"
            # 若某些 tumor 沒有這個 topk，會缺值 -> 用 nan 補
            vals = []
            for t in tumors:
                g = sub[sub["Tumor"] == t]
                vals.append(float(g["C_index_mean"].iloc[0]) if len(g) else np.nan)

        elif MODE == "best_over_topk":
            best = pick_best_topk_per_tumor_for_model(sub)
            # map tumor -> (cindex, topk)
            best_map = {
                r["Tumor"]: (float(r["C_index_mean"]), int(r["TOPK"]))
                for _, r in best.iterrows()
            }
            vals = []
            topk_tags = []
            for t in tumors:
                if t in best_map:
                    vals.append(best_map[t][0])
                    topk_tags.append(best_map[t][1])
                else:
                    vals.append(np.nan)
                    topk_tags.append(None)

            # 標題帶上「每癌種各自最佳 TOPK」
            # 若你想像你圖那樣只顯示 model 名稱，也可以改成 title=model...
            title = f"{model} Performance Across 9 Tumors (best TOPK per tumor)"

        else:
            raise ValueError("MODE must be 'fixed_topk' or 'best_over_topk'")

        # 若有 nan，先檢查
        if np.isnan(vals).any():
            missing = [tumors[i] for i,v in enumerate(vals) if np.isnan(v)]
            print(f"[WARN] model={model} missing tumors:", missing)
            # 你可以選擇：跳過、或把 nan 用 0.5 補
            # 這裡我用 0.5 補，避免雷達圖畫不起來
            vals = [0.5 if (isinstance(v,float) and np.isnan(v)) else v for v in vals]

        out_png = os.path.join(OUTDIR, f"{model}_radar.png")
        radar_plot(tumors, vals, title, out_png)
        print("✅ saved:", out_png)

    print("\nDone. Output dir:", OUTDIR)


if __name__ == "__main__":
    main()


# In[ ]:




